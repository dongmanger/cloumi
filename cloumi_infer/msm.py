# -*- coding: utf-8 -*-
"""MSM：记忆空间模型（Memory Space Model）的可训练实现。

理论公式 -> 算子：

    空间分块    M = {m_1..m_N}                 -> 状态 [B, N, H, hd, hd]
    哈希定位    P = H(k) mod M                 -> 归一化球面 LSH：argmax(k_hat @ R_hat)
    增量更新    m_p(t) = m_p(t-1) + v_t ⊗ k_t  -> scatter_add，纯加性、不自引用
    检索读出    r_t = m_{p_q(t)}(t)^T q_t      -> gather + einsum
    归一化      线性注意力分母 Z               -> 防止读出量级随写入数线性增长

并行结构：
    - 块间：scatter_add / gather 天然按块并行；
    - 时间维：chunk 间串行 C = L/S 次，chunk 内 O(S^2) 全并行；
    - 反向：前向全部可微，autograd 的反向图与前向同构
      => 反向串行点同样是 C 次（不是 L 次），chunk 内同样并行。

反向可并行的数学条件：
    更新是纯加性 m(t) = m(t-1) + Δ_t，且 Δ_t 不含 m 自身，展开为 m(T)=ΣΔ_t，
    即前缀和（可结合运算）。BPTT 梯度是它的转置，无需逐 token 串行回传。
    改成 delta rule（Δ 依赖 m）会立即破坏该性质。

本版相对 v1 的优化：
    1. 归一化分母 Z（φ(k)=elu(k)+1），读出尺度稳定 -> 可训练；
    2. 多 head（mem_dim 拆 H 份），同块内多子空间并行；
    3. pre-LN + 残差 + dropout，可直接当 Transformer/Helix 的一层；
    4. 哈希输入归一化 + 可选路由噪声；提供 load_balance_loss 监控/正则；
    5. 路由用输入 h（读写共享），保证同一 token 的读写地址一致；
    6. 输入依赖写入门控 g(x)=sigmoid(gate(x))（不看 M），抑制无关 token 的写入，
       且不破坏纯加性 -> 前缀和与反向并行性不变。

仍未实现（存储层工程，正交于梯度）：
    - LRU 淘汰：不可微；训练期应关闭，推理期再开，并用 Seq_id 做版本号。
    - 分层卸载：VRAM/RAM/Disk 搬移；注意反向要再 load 一次，且 O(K·d) 省的是
      状态/参数，BPTT 的激活不在这个账里。

用法：
    py -3 Nucleus/nucleus/text/msm.py      # 自检
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .neuromod import token_novelty
except ImportError:                      # 直接运行本文件自检时无包上下文
    from neuromod import token_novelty


class MSM(nn.Module):
    """MSM 记忆层：序列写入 N 个哈希寻址的记忆块，并在每个位置读回。"""

    def __init__(self, dim, mem_dim=None, n_blocks=64, n_heads=4, chunk=64,
                 dropout=0.0, route_noise=0.0, eps=1e-6, use_neuromod=False):
        super().__init__()
        mem_dim = mem_dim or dim
        assert mem_dim % n_heads == 0, "mem_dim 必须能被 n_heads 整除"
        self.dim = dim
        self.mem_dim = mem_dim
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.head_dim = mem_dim // n_heads
        self.chunk = chunk
        self.route_noise = route_noise
        self.eps = eps
        # 写入许可：None = 全部块可写；bool tensor [n_blocks] = 按块开关。
        # 睡眠期整体关闭，防止 dreaming 的不可靠内容污染参数内记忆。
        self.write_mask = None

        self.ln = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, mem_dim, bias=False)
        self.k_proj = nn.Linear(dim, mem_dim, bias=False)
        self.v_proj = nn.Linear(dim, mem_dim, bias=False)
        self.gate_proj = nn.Linear(dim, mem_dim)   # 输入依赖写入门控（不看 M，保持纯加性）
        self.out = nn.Linear(mem_dim, dim)
        self.drop = nn.Dropout(dropout)
        # 逐 token 新奇度调制写入强度（零初始化 -> 恒等）。只在 use_neuromod 时
        # 建参数，保证旧 ckpt（无该参数）仍能严格加载。
        self.ach_gain = nn.Parameter(torch.zeros(1)) if use_neuromod else None

        # 哈希投影：固定随机、不参与训练 -> 同一 token 永远落同一块。
        # 输入是 h（dim 维），所以投影形状为 [dim, n_blocks]。
        self.register_buffer(
            "hash_proj",
            F.normalize(torch.randn(dim, n_blocks), dim=0),
        )

    def set_write_mask(self, allow):
        """设置写入许可。

        allow=None      ：全部块可写（默认）
        allow=False/True：全局关闭/开启写入
        allow=tensor    ：长度 n_blocks 的 bool 掩码，按块选择性写入
        """
        if allow is None:
            self.write_mask = None
        elif isinstance(allow, bool):
            self.write_mask = torch.full(
                (self.n_blocks,), allow, dtype=torch.bool,
                device=self.hash_proj.device)
        else:
            self.write_mask = allow.to(dtype=torch.bool)

    # ---------- 路由 ----------
    def _route(self, z):
        """z: [B, L, dim] -> p: [B, L]。地址路由：读写共用同一输入表示。"""
        logits = F.normalize(z, dim=-1) @ self.hash_proj
        if self.training and self.route_noise > 0:
            logits = logits + self.route_noise * torch.randn_like(logits)
        return logits.argmax(dim=-1)

    def load_balance_loss(self, p):
        """路由均衡度：N * Σ f_i^2。1.0 = 完美均匀，N = 全挤一块。"""
        freq = torch.bincount(p.reshape(-1), minlength=self.n_blocks).float()
        freq = freq / freq.sum().clamp_min(1.0)
        return self.n_blocks * (freq ** 2).sum()

    # ---------- 分块并行前向 ----------
    def forward(self, x):
        B, L, _ = x.shape
        S = self.chunk
        pad = (-L) % S
        if pad:
            x = torch.cat([x, x.new_zeros(B, pad, self.dim)], dim=1)
        Lp = x.shape[1]

        h = self.ln(x)
        q = self.q_proj(h).view(B, Lp, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(B, Lp, self.n_heads, self.head_dim)
        v = self.v_proj(h).view(B, Lp, self.n_heads, self.head_dim)
        qq = F.elu(q) + 1.0                     # 读出 key（非负，供分母 Z）
        kk = F.elu(k) + 1.0                     # 写入 key
        # 写入 value 用下一个 token：m[k_t] += k_t ⊗ v_{t+1}，形成 key->value 关联。
        # 自关联 k_t⊗v_t 只能存"token 自己"，无法做查表（因果模型在 t 处看不到 t+1）。
        v_write = torch.cat([v[:, 1:], torch.zeros_like(v[:, -1:])], dim=1)
        g_pre = self.gate_proj(h)
        if self.ach_gain is not None:
            nov = token_novelty(h)                     # [B,Lp] 逐 token 新奇度
            g_pre = g_pre + self.ach_gain * (nov - 0.5).unsqueeze(-1)
        g = torch.sigmoid(g_pre).view(
            B, Lp, self.n_heads, self.head_dim)  # 写入门控：抑制无关 token
        # 地址路由：读写共用 h，保证同一 token 的写入和读取落在同一块
        p_k = p_q = self._route(h)

        M = x.new_zeros(B, self.n_blocks, self.n_heads,
                        self.head_dim, self.head_dim)
        Z = x.new_zeros(B, self.n_blocks, self.n_heads, self.head_dim)

        outs = []
        for c0 in range(0, Lp, S):
            sl = slice(c0, c0 + S)
            qc, vc = qq[:, sl], v_write[:, sl]
            kc = g[:, sl] * kk[:, sl]                        # 门控后的写入 key
            pk, pq = p_k[:, sl], p_q[:, sl]
            if self.write_mask is not None:
                kc = kc * self.write_mask[pk].to(kc.dtype).unsqueeze(-1).unsqueeze(-1)
            n = qc.shape[1]

            # (1) chunk 内：因果 + 同块 的精确检索（O(S^2)，全并行）
            sim = torch.einsum("bthd,bshd->bhts", qc, kc)
            causal = torch.ones(n, n, device=x.device,
                                dtype=torch.bool).tril(diagonal=-1)
            same = pq.unsqueeze(-1) == pk.unsqueeze(1)      # [B,n,n]
            sim = sim.masked_fill(~(causal.unsqueeze(0) & same)[:, None], 0.0)
            num = torch.einsum("bhts,bshd->bthd", sim, vc)
            den = sim.sum(dim=-1).permute(0, 2, 1).unsqueeze(-1)  # [B,n,H,1]

            # (2) chunk 间：读本 chunk 之前的块状态
            idx = pq[:, :, None, None, None].expand(
                B, n, self.n_heads, self.head_dim, self.head_dim)
            Mq = M.gather(1, idx)                            # [B,n,H,hd,hd]
            num = num + torch.einsum("bthd,bthde->bthe", qc, Mq)
            idxz = pq[:, :, None, None].expand(B, n, self.n_heads, self.head_dim)
            Zq = Z.gather(1, idxz)                           # [B,n,H,hd]
            den = den + (qc * Zq).sum(dim=-1, keepdim=True)

            r = (num / (den + self.eps)).reshape(B, n, self.mem_dim)
            outs.append(x[:, sl] + self.drop(self.out(r)))

            # (3) 增量更新：整个 chunk 的写入聚合进状态（同块自动累加）
            outer = kc.unsqueeze(-1) * vc.unsqueeze(-2)      # [B,n,H,hd,hd]
            idx_w = pk[:, :, None, None, None].expand(
                B, n, self.n_heads, self.head_dim, self.head_dim)
            M = M.scatter_add(1, idx_w, outer)
            idx_zw = pk[:, :, None, None].expand(B, n, self.n_heads, self.head_dim)
            Z = Z.scatter_add(1, idx_zw, kc)

        return torch.cat(outs, dim=1)[:, :L]

    # ---------- 增量解码 ----------
    def init_state(self, batch, device=None, dtype=None):
        """增量解码所需的记忆状态。"""
        dev = device if device is not None else self.hash_proj.device
        dt = dtype if dtype is not None else self.hash_proj.dtype
        return {
            "M": torch.zeros(batch, self.n_blocks, self.n_heads,
                             self.head_dim, self.head_dim, device=dev, dtype=dt),
            "Z": torch.zeros(batch, self.n_blocks, self.n_heads,
                             self.head_dim, device=dev, dtype=dt),
            "pend": None,   # (kk, g, p)：上一步待写入的 key，value 等本步算出
        }

    def step(self, x, cache):
        """单 token 前向，O(1) 每步。

        序列版的写入是 m[k_t] += k_t ⊗ v_{t+1}（用下一个 token 的 value），
        所以这里必须延迟一步：本步先补写上一步的 key ⊗ 本步的 value，再读出。

        x: [B, dim] -> out: [B, dim]
        """
        B = x.shape[0]
        h = self.ln(x)
        q = self.q_proj(h).view(B, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(B, self.n_heads, self.head_dim)
        v = self.v_proj(h).view(B, self.n_heads, self.head_dim)
        qq = F.elu(q) + 1.0
        kk = F.elu(k) + 1.0
        g_pre = self.gate_proj(h)
        if self.ach_gain is not None:
            prev = cache.get("prev_h")
            if prev is None:
                nov = h.new_full((B,), 0.5)        # 首 token：中性
            else:
                cos = (F.normalize(h, dim=-1)
                       * F.normalize(prev, dim=-1)).sum(dim=-1)
                nov = (0.5 * (1.0 - cos)).clamp(0.0, 1.0)
            cache["prev_h"] = h
            g_pre = g_pre + self.ach_gain * (nov - 0.5).unsqueeze(-1)
        g = torch.sigmoid(g_pre).view(B, self.n_heads, self.head_dim)
        p = self._route(h)                                  # [B]

        M, Z = cache["M"], cache["Z"]
        idx_m = p.view(B, 1, 1, 1, 1).expand(
            B, 1, self.n_heads, self.head_dim, self.head_dim)
        idx_z = p.view(B, 1, 1, 1).expand(B, 1, self.n_heads, self.head_dim)

        # (1) 补写上一步：kg_{t-1} ⊗ v_t
        pend = cache.get("pend")
        if pend is not None:
            pk, pg, pp = pend
            kg_prev = pg * pk                               # [B,H,hd]
            if self.write_mask is not None:
                kg_prev = kg_prev * self.write_mask[pp].to(kg_prev.dtype).view(B, 1, 1)
            outer = kg_prev.unsqueeze(-1) * v.unsqueeze(-2)  # [B,H,hd,hd]
            idx_p = pp.view(B, 1, 1, 1, 1).expand(
                B, 1, self.n_heads, self.head_dim, self.head_dim)
            idx_pz = pp.view(B, 1, 1, 1).expand(B, 1, self.n_heads, self.head_dim)
            M = M.scatter_add(1, idx_p, outer.unsqueeze(1))
            Z = Z.scatter_add(1, idx_pz, kg_prev.unsqueeze(1))

        # (2) 读出
        Mq = M.gather(1, idx_m).squeeze(1)                  # [B,H,hd,hd]
        num = torch.einsum("bhd,bhde->bhe", qq, Mq)
        Zq = Z.gather(1, idx_z).squeeze(1)                  # [B,H,hd]
        den = (qq * Zq).sum(dim=-1, keepdim=True) + self.eps
        r = (num / den).reshape(B, self.mem_dim)
        out = x + self.drop(self.out(r))

        cache["M"], cache["Z"] = M, Z
        cache["pend"] = (kk, g, p)
        return out, cache

    # ---------- 逐 token 串行参考实现（仅用于自检） ----------
    def forward_serial(self, x):
        B, L, _ = x.shape
        h = self.ln(x)
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(B, L, self.n_heads, self.head_dim)
        v = self.v_proj(h).view(B, L, self.n_heads, self.head_dim)
        qq = F.elu(q) + 1.0
        kk = F.elu(k) + 1.0
        v_write = torch.cat([v[:, 1:], torch.zeros_like(v[:, -1:])], dim=1)
        g = torch.sigmoid(self.gate_proj(h)).view(
            B, L, self.n_heads, self.head_dim)
        p_k = p_q = self._route(h)

        M = x.new_zeros(B, self.n_blocks, self.n_heads,
                        self.head_dim, self.head_dim)
        Z = x.new_zeros(B, self.n_blocks, self.n_heads, self.head_dim)
        outs = []
        for t in range(L):
            # 先读
            idx = p_q[:, t][:, None, None, None, None].expand(
                B, 1, self.n_heads, self.head_dim, self.head_dim)
            Mq = M.gather(1, idx).squeeze(1)
            num = torch.einsum("bhd,bhde->bhe", qq[:, t], Mq)
            idxz = p_q[:, t][:, None, None, None].expand(
                B, 1, self.n_heads, self.head_dim)
            Zq = Z.gather(1, idxz).squeeze(1)
            den = (qq[:, t] * Zq).sum(dim=-1, keepdim=True) + self.eps
            r = (num / den).reshape(B, self.mem_dim)
            outs.append(x[:, t] + self.drop(self.out(r)))
            # 后写
            kg = g[:, t] * kk[:, t]
            outer = kg.unsqueeze(-1) * v_write[:, t].unsqueeze(-2)
            idx_w = p_k[:, t][:, None, None, None, None].expand(
                B, 1, self.n_heads, self.head_dim, self.head_dim)
            M = M.scatter_add(1, idx_w, outer[:, None])
            idx_zw = p_k[:, t][:, None, None, None].expand(
                B, 1, self.n_heads, self.head_dim)
            Z = Z.scatter_add(1, idx_zw, kg[:, None])
        return torch.stack(outs, dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, D = 3, 130, 32
    H, NB = 4, 16
    m = MSM(D, mem_dim=32, n_blocks=NB, n_heads=H, chunk=64, dropout=0.0)
    m.eval()
    x = torch.randn(B, L, D)

    y_fast = m(x)
    y_ref = m.forward_serial(x)

    print(f"输出形状              : {tuple(y_fast.shape)}")
    print(f"输出 std              : {y_fast.std().item():.3f}（归一化后应在 ~1 量级）")
    print(f"分块 vs 串行 最大误差 : {(y_fast - y_ref).abs().max().item():.3e}")

    # 因果性：篡改未来 token，过去输出不应变化
    x2 = x.clone()
    x2[:, 70:] = torch.randn_like(x2[:, 70:])
    y2 = m(x2)
    print(f"因果性(t<70 最大差)   : "
          f"{(y_fast[:, :70] - y2[:, :70]).abs().max().item():.3e}")

    # 路由负载
    with torch.no_grad():
        h = m.ln(x)
        p = m._route(h)
        freq = torch.bincount(p.reshape(-1), minlength=NB).float()
        freq = freq / freq.sum()
        ent = -(freq * (freq + 1e-9).log()).sum()
        print(f"路由占比 min/max      : {freq.min().item():.3f} / {freq.max().item():.3f}")
        print(f"路由熵                : {ent.item():.3f} / {math.log(NB):.3f}（越大越均衡）")
        print(f"load_balance_loss     : {m.load_balance_loss(p).item():.3f}（1.0=均匀）")
        g_mean = torch.sigmoid(m.gate_proj(m.ln(x))).mean().item()
        print(f"写入门控均值          : {g_mean:.3f}（0.5=初始开一半）")

    # 反向：确认梯度能回到 q/k/v/out/ln
    m.train()
    m.zero_grad()
    m(x).square().mean().backward()
    print(f"梯度均值 q/k/v        : "
          f"{m.q_proj.weight.grad.abs().mean().item():.3e} / "
          f"{m.k_proj.weight.grad.abs().mean().item():.3e} / "
          f"{m.v_proj.weight.grad.abs().mean().item():.3e}")
    print(f"门控梯度均值          : "
          f"{m.gate_proj.weight.grad.abs().mean().item():.3e}")
    print(f"哈希投影梯度          : {m.hash_proj.grad}"
          "（None = 路由不可微，符合设计）")
