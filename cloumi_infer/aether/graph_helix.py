"""Helix 骨干的 AetherFlow 图后端（单 token 增量解码）。

与 ``graph_llama`` 的差别：

- Helix 的全局通路是 SSM 递推，状态无法从整段 forward 里一次导出，因此只建
  ``S=1`` 的 step 图，宿主逐 token 推进（``has_native_prefill=False``）；
- 窗口注意力只看最近 ``window`` 个 token，图里 cache 宽度固定为 ``window``，
  每步用 slice + concat 做左移追加，不需要像 Llama 那样按 KV 长度分桶；
- 每层有 ``h``（SSM 状态）与 ``k``/``v``（窗口 KV）三份 cache。

图是纯函数 IR（没有可变状态），所以 cache 以"整段张量输入 + 整段张量输出"
的形式进出图；宿主负责把输出写回 numpy cache。

带跨步隐藏状态或图外数据结构的附属结构（记忆槽 / MSM / MoE / Hadamard /
RWKV 通道混合 / 路由门 / 调质 / Engram / 共享层 / delta 规则 / 量化状态）
无法在图里等价表达，一律显式抛 ``NotImplementedError``——宁可明确拒绝，
也不要"看似能跑、结果悄悄错"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch

from . import import_af


@dataclass
class HelixGraph:
    """一张 Helix step 图及其元数据。"""

    graph: object
    batch: int
    hidden_size: int
    d_inner: int
    d_state: int
    num_layers: int
    num_heads: int
    head_dim: int
    window: int
    use_rope: bool
    weight_names: List[str] = field(default_factory=list)
    weight_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    cache_names: List[str] = field(default_factory=list)

    @property
    def input_names(self) -> List[str]:
        names = ["ids"]
        if self.use_rope:
            names += ["cos", "sin"]
        names += ["mask", "one"]
        return names + self.weight_names + self.cache_names

    @property
    def output_names(self) -> List[str]:
        names = ["logits"]
        for i in range(self.num_layers):
            names += ["h%d_out" % i, "k%d_out" % i, "v%d_out" % i]
        return names


def _unsupported(model) -> List[str]:
    """列出会让图语义失效的附属结构（去重、稳定排序）。"""
    issues = []
    if getattr(model, "engram", None) is not None:
        issues.append("engram")
    if getattr(model, "shared_layers", False):
        issues.append("shared_layers")
    for i, blk in enumerate(model.layers):
        tag = "layers[%d]" % i
        if getattr(blk, "memory", None) is not None:
            issues.append(tag + ".memory")
        if getattr(blk, "msm", None) is not None:
            issues.append(tag + ".msm")
        if getattr(blk, "use_moe", False):
            issues.append(tag + ".moe")
        if getattr(blk, "pfc", None) is not None:
            issues.append(tag + ".pfc_gate")
        if getattr(blk, "mod_scale", None) is not None:
            issues.append(tag + ".neuromod")
        ssm = blk.ssm
        if getattr(ssm, "delta", False):
            issues.append(tag + ".delta")
        if getattr(ssm, "frozen_state", False):
            issues.append(tag + ".frozen_state")
    return sorted(set(issues))


def _softplus(g, x, one):
    """数值稳定的 softplus：max(x,0) + log(1 + exp(-|x|))。

    直接 ``log(1+exp(x))`` 在 x 较大时 exp 溢出；这里用 clamp 拼出 |x|，
    指数项始终 <= 0，与 torch 的 softplus 在 float32 下误差 ~1e-7。
    """
    xp = g.clamp(x, min=0.0)
    xn = g.clamp(g.neg(x), min=0.0)
    ax = g.add(xp, xn)
    return g.add(xp, g.log(g.add(g.exp(g.neg(ax)), one)))


def _rope_split(g, x, cos, sin, dim):
    """split-half RoPE：与 helix._apply_rotary 完全一致。

    x: [B,H,dim]；cos/sin: [1,1,dim//2]。cos/sin 只保留 dim//2（前后半段共享频率）。
    """
    half = dim // 2
    x1 = g.slice(x, dim=-1, start=0, stop=half)
    x2 = g.slice(x, dim=-1, start=half, stop=dim)
    first = g.sub(g.mul(x1, cos), g.mul(x2, sin))
    second = g.add(g.mul(x1, sin), g.mul(x2, cos))
    return g.concat(first, second, axis=-1)


def _walsh(g, x, dim: int, batch: int):
    """无归一化的快速 Walsh-Hadamard 变换（蝶形：reshape + 加减，O(n log n)）。

    与 ``helix._hadamard_transform`` 的 Sylvester 构造严格等价；归一化因子
    1/dim 在权重侧预先乘进 HadamardMix 的 d（H 是线性的，可提出）。
    """
    cur = x
    k = 1
    while k < dim:
        blocks = g.reshape(cur, shape=(batch, dim // (2 * k), 2, k))
        lo = g.reshape(g.slice(blocks, dim=2, start=0, stop=1),
                       shape=(batch, dim // (2 * k), k))
        hi = g.reshape(g.slice(blocks, dim=2, start=1, stop=2),
                       shape=(batch, dim // (2 * k), k))
        cur = g.reshape(g.concat(g.add(lo, hi), g.sub(lo, hi), axis=2),
                        shape=(batch, dim))
        k *= 2
    return cur


def _hadamard_mix(g, x, d, dim: int, batch: int):
    """HadamardMix：y = H @ (d ⊙ (H @ x))，d 已按 1/dim 预缩放。"""
    return _walsh(g, g.mul(_walsh(g, x, dim, batch), d), dim, batch)


def build_helix_graph(model, batch: int = 1) -> HelixGraph:
    """为 HelixLM 建一张 S=1 的 step 图。

    batch 必须固定（图里所有维都是静态的）；换 batch 就是另一张图。
    """
    af = import_af()
    from aetherflow.ir.types import f32, i32

    bad = _unsupported(model)
    if bad:
        raise NotImplementedError(
            "AetherFlow 图后端暂不支持这些 Helix 附属结构：%s。"
            "请关闭对应开关后重建模型（例如 use_engram=False、use_moe=False、"
            "qkv_rank/MLA/hadamard/route_gate/rwkv_cm 可用，"
            "memory/msm/neuromod/delta/frozen_state/shared_layers 不可用）。"
            % "、".join(bad)
        )

    blk0 = model.layers[0]
    E = int(blk0.ln.weight.shape[0])
    D = int(blk0.d_inner)
    N = int(blk0.ssm.d_state)
    H = int(blk0.n_heads)
    KH = int(blk0.kv_heads)
    hd = int(blk0.head_dim)
    W = int(blk0.window)
    V = int(model.out_head.out_features)
    n_layers = int(model.num_layers)
    use_rope = bool(blk0.use_rope)
    eps = float(blk0.ln.eps)
    final_eps = float(model.ln_final.eps)

    if W < 1:
        raise ValueError("window 必须 >= 1，得到 %d" % W)
    if H * hd != D:
        raise ValueError("n_heads * head_dim (%d) 与 d_inner (%d) 不一致" % (H * hd, D))
    if use_rope and hd % 2 != 0:
        raise ValueError("RoPE 要求 head_dim 为偶数，得到 %d" % hd)
    for i, blk in enumerate(model.layers):
        shape = (int(blk.ln.weight.shape[0]), int(blk.d_inner),
                 int(blk.ssm.d_state), int(blk.n_heads), int(blk.kv_heads),
                 int(blk.head_dim), int(blk.window), bool(blk.use_rope))
        base = (E, D, N, H, KH, hd, W, use_rope)
        if shape != base:
            raise ValueError("第 %d 层形状/开关与第 0 层不一致：%r != %r" % (i, shape, base))

    g = af.Graph("helix_b%d" % int(batch))
    weight_names: List[str] = []
    weight_shapes: Dict[str, Tuple[int, ...]] = {}
    cache_names: List[str] = []

    def weight(name: str, shape: Tuple[int, ...]):
        shape = tuple(int(x) for x in shape)
        weight_names.append(name)
        weight_shapes[name] = shape
        return g.input(name, f32[shape])

    ids = g.input("ids", i32[(batch,)])
    if use_rope:
        half = hd // 2
        cos = g.input("cos", f32[(1, half)])
        sin = g.input("sin", f32[(1, half)])
        cos3 = g.reshape(cos, shape=(1, 1, half))
        sin3 = g.reshape(sin, shape=(1, 1, half))
    else:
        cos3 = sin3 = None
    mask = g.input("mask", f32[(1, 1, 1, W)])
    one = g.input("one", f32[(1,)])

    tok_emb = weight("w.tok_emb.weight", (V, E))
    x = g.embedding(tok_emb, ids)                      # [B, E]

    outs: List[Tuple[str, object]] = []

    for i in range(n_layers):
        p = "layers.%d." % i
        ln_w = weight("w." + p + "ln.weight", (E,))
        ln_b = weight("w." + p + "ln.bias", (E,))
        if bool(blk0.use_hadamard):
            d_mix_x = weight("w." + p + "mix_x.d", (D,))
            d_mix_z = weight("w." + p + "mix_z.d", (D,))
            w_in = None
        else:
            w_in = weight("w." + p + "in_proj.weight", (E, 2 * D))
            d_mix_x = d_mix_z = None
        w_x = weight("w." + p + "ssm.x_proj.weight", (D, 2 * N + D))
        w_dt = weight("w." + p + "ssm.dt_proj.weight", (D, D))
        b_dt = weight("w." + p + "ssm.dt_proj.bias", (D,))
        ssm_d = weight("w." + p + "ssm.D", (D,))
        ssm_a = weight("w." + p + "ssm.a", (D,))

        h_in = x
        xn = g.layernorm(x, ln_w, ln_b, axes=(-1,), eps=eps)
        if bool(blk0.use_hadamard):
            x_in = _hadamard_mix(g, xn, d_mix_x, D, batch)
            z = _hadamard_mix(g, xn, d_mix_z, D, batch)
        else:
            xz = g.matmul(xn, w_in)                    # [B, 2D]
            x_in = g.slice(xz, dim=-1, start=0, stop=D)
            z = g.slice(xz, dim=-1, start=D, stop=2 * D)

        # ---- 全局通路：多尺度选择性 SSM 递推一步 ----
        sxz = g.matmul(x_in, w_x)                      # [B, 2N+D]
        bv = g.slice(sxz, dim=-1, start=0, stop=N)
        cv = g.slice(sxz, dim=-1, start=N, stop=2 * N)
        dt_in = g.slice(sxz, dim=-1, start=2 * N, stop=2 * N + D)
        dt = g.add(g.matmul(dt_in, w_dt), b_dt)        # [B, D]
        dt = g.clamp(_softplus(g, dt, one), max=2.0)
        log_a = g.clamp(g.mul(dt, ssm_a), min=-4.0, max=0.0)
        decay = g.exp(log_a)                           # [B, D]

        h_prev = g.input("h%d" % i, f32[(batch, D, N)])
        cache_names.append("h%d" % i)
        term_h = g.mul(g.reshape(decay, shape=(batch, D, 1)), h_prev)
        term_u = g.mul(g.reshape(g.mul(dt, x_in), shape=(batch, D, 1)),
                       g.reshape(bv, shape=(batch, 1, N)))
        h_new = g.add(term_h, term_u)                  # [B, D, N]
        # y = sum_n Cv[n] * h_new[d,n]（批量 matmul，比 sum 少一次归约）
        y_global = g.reshape(g.matmul(h_new, g.reshape(cv, shape=(batch, N, 1))),
                             shape=(batch, D))
        y_global = g.add(y_global, g.mul(ssm_d, x_in))

        # ---- 局部通路：窗口 softmax 注意力（cache 左移追加） ----
        if int(blk0.qkv_rank) > 0:
            w_qd = weight("w." + p + "q_down.weight", (D, int(blk0.qkv_rank)))
            w_qu = weight("w." + p + "q_up.weight", (int(blk0.qkv_rank), H * hd))
            q = g.matmul(g.matmul(x_in, w_qd), w_qu)
        else:
            w_q = weight("w." + p + "q_proj.weight", (D, H * hd))
            q = g.matmul(x_in, w_q)
        q = g.reshape(q, shape=(batch, H, hd))

        if bool(blk0.use_mla):
            r = int(blk0.kv_rank)
            w_kd = weight("w." + p + "kv_down.weight", (D, r))
            w_ku = weight("w." + p + "k_up.weight", (r, KH * hd))
            w_vu = weight("w." + p + "v_up.weight", (r, KH * hd))
            lat = g.matmul(x_in, w_kd)
            k = g.reshape(g.matmul(lat, w_ku), shape=(batch, KH, hd))
            v = g.reshape(g.matmul(lat, w_vu), shape=(batch, KH, hd))
        else:
            w_kv = weight("w." + p + "kv_proj.weight", (D, 2 * KH * hd))
            kv = g.reshape(g.matmul(x_in, w_kv), shape=(batch, 2, KH, hd))
            k = g.reshape(g.slice(kv, dim=1, start=0, stop=1), shape=(batch, KH, hd))
            v = g.reshape(g.slice(kv, dim=1, start=1, stop=2), shape=(batch, KH, hd))

        if KH < H:
            rep = H // KH
            k = g.reshape(
                g.broadcast_to(g.reshape(k, shape=(batch, KH, 1, hd)),
                               shape=(batch, KH, rep, hd)),
                shape=(batch, H, hd))
            v = g.reshape(
                g.broadcast_to(g.reshape(v, shape=(batch, KH, 1, hd)),
                               shape=(batch, KH, rep, hd)),
                shape=(batch, H, hd))

        if use_rope:
            q = _rope_split(g, q, cos3, sin3, hd)
            k = _rope_split(g, k, cos3, sin3, hd)

        k_old = g.input("k%d" % i, f32[(batch, H, W, hd)])
        v_old = g.input("v%d" % i, f32[(batch, H, W, hd)])
        cache_names += ["k%d" % i, "v%d" % i]
        k3 = g.reshape(k, shape=(batch, H, 1, hd))
        v3 = g.reshape(v, shape=(batch, H, 1, hd))
        if W > 1:
            k_all = g.concat(g.slice(k_old, dim=2, start=1, stop=W), k3, axis=2)
            v_all = g.concat(g.slice(v_old, dim=2, start=1, stop=W), v3, axis=2)
        else:
            k_all, v_all = k3, v3

        ctx = g.attention(g.reshape(q, shape=(batch, H, 1, hd)), k_all, v_all, mask,
                          scale=hd ** -0.5, dropout=0.0)
        y_local = g.reshape(ctx, shape=(batch, D))

        # ---- 门控融合 + 通道混合 + 残差 ----
        fused = g.mul(g.add(y_global, y_local), g.silu(z))
        if bool(blk0.use_route_gate):
            w_rg = weight("w." + p + "route_gate.gate.weight", (E, 1))
            fused = g.mul(fused, g.sigmoid(g.matmul(xn, w_rg)))
        if bool(blk0.use_rwkv_cm):
            w_cr = weight("w." + p + "cm_r.weight", (D, D))
            w_ck = weight("w." + p + "cm_k.weight", (D, D))
            w_cv = weight("w." + p + "cm_v.weight", (D, D))
            r = g.sigmoid(g.matmul(fused, w_cr))
            kk = g.clamp(g.matmul(fused, w_ck), min=0.0)     # relu(k)
            vv = g.matmul(fused, w_cv)
            fused = g.mul(r, g.mul(vv, g.mul(kk, kk)))
        if bool(blk0.use_hadamard):
            d_mix_o = weight("w." + p + "out_mix.d", (D,))
            x = g.add(h_in, _hadamard_mix(g, fused, d_mix_o, D, batch))
        else:
            w_out = weight("w." + p + "out_proj.weight", (D, E))
            x = g.add(h_in, g.matmul(fused, w_out))

        outs.append(("h%d_out" % i, h_new))
        outs.append(("k%d_out" % i, k_all))
        outs.append(("v%d_out" % i, v_all))

    lnf_w = weight("w.ln_final.weight", (E,))
    lnf_b = weight("w.ln_final.bias", (E,))
    w_head = weight("w.out_head.weight", (E, V))
    h = g.layernorm(x, lnf_w, lnf_b, axes=(-1,), eps=final_eps)
    logits = g.matmul(h, w_head)                       # [B, V]

    g.output(logits, "logits")
    for name, value in outs:
        g.output(value, name)
    g.seal()

    return HelixGraph(
        graph=g,
        batch=int(batch),
        hidden_size=E,
        d_inner=D,
        d_state=N,
        num_layers=n_layers,
        num_heads=H,
        head_dim=hd,
        window=W,
        use_rope=use_rope,
        weight_names=weight_names,
        weight_shapes=weight_shapes,
        cache_names=cache_names,
    )


def flat_helix_weights(model) -> Dict[str, np.ndarray]:
    """Helix 图输入权重：复用 ``flat_weights``，再补上每层的派生衰减标量 a。

    ``a = (-exp(A_log))[arange(D)*S//D]`` 在 torch 里是每步现算的常量，
    与输入无关，这里预计算成 f32 数组直接喂图（避免在图里做不支持的 gather）。
    """
    from .graph_llama import flat_weights

    out = flat_weights(model)
    D = int(model.layers[0].d_inner)
    # HadamardMix 在 torch 里每次变换都除 sqrt(D)（两次共 1/D）；图里不除，
    # 而是把 1/D 预先乘进可学习对角 d（H 线性，可提出），省掉标量除法算子。
    if getattr(model.layers[0], "use_hadamard", False):
        for i in range(int(model.num_layers)):
            for name in ("mix_x", "mix_z", "out_mix"):
                key = "w.layers.%d.%s.d" % (i, name)
                if key in out:
                    out[key] = np.ascontiguousarray(out[key] / float(D))
    for i in range(int(model.num_layers)):
        blk = model.layers[0] if getattr(model, "shared_layers", False) else model.layers[i]
        ssm = blk.ssm
        S = int(ssm.n_scales)
        a_log = ssm.A_log.detach().to("cpu", dtype=torch.float32).numpy()
        a_full = -np.exp(a_log).astype(np.float32)      # [S]
        group = (np.arange(D) * S // D).astype(np.int64)
        out["w.layers.%d.ssm.a" % i] = np.ascontiguousarray(a_full[group])
    return out


def window_mask(pos: int, window: int) -> np.ndarray:
    """窗口注意力的加性掩码 [1,1,1,W]：越界位置 -1e9（softmax 后为 0）。"""
    idx = np.arange(int(window))
    valid = (int(pos) - (int(window) - 1) + idx) >= 0
    m = np.where(valid, np.float32(0.0), np.float32(-1e9))
    return m.astype(np.float32).reshape(1, 1, 1, int(window))
