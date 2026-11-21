"""Llama 系骨干的 AetherFlow 图。

一张图同时覆盖「整段 prefill」与「单 token step」：两者只差 ``seq``；
cache 只负责提供历史的 k/v，新 k/v 由图输出，由宿主拼接。

形状约定（全部静态）
--------------------
- ``B`` batch、``S`` 本次喂入的 token 数、``KV`` 拼接后的 cache 总宽
  （``KV >= S``；``KV - S`` 是历史宽度）。
- 布局统一 ``[B, H, L, hd]``；GQA 用 reshape → broadcast_to → reshape 展开，
  因为 numpy 广播不允许 ``KH=2 → H=4``（只有 1 才能广播）。
- 线性权重以**预转置**形式喂入（``[in, out]``）。AetherFlow 的 ``matmul``
  就是 numpy 语义，转置放在宿主侧只做一次，图里少一组 transpose 节点。

RoPE 用 HF 的 ``rotate_half``（前后半段）：与 ``LlamaLM`` 的
``_rotate_half`` 完全一致，cos/sin 由宿主按同一份 ``RotaryEmbedding`` 算好。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import import_af
from ..llama import LlamaConfig


@dataclass
class LlamaGraph:
    """一张构建好的 Llama 图 + 它需要的输入清单。"""

    graph: object
    cfg: LlamaConfig
    batch: int
    seq: int
    kv_len: int
    weight_names: List[str]
    weight_shapes: Dict[str, Tuple[int, ...]]
    cache_names: List[str]

    @property
    def input_names(self) -> List[str]:
        return ["ids", "cos", "sin", "mask"] + self.weight_names + self.cache_names

    @property
    def output_names(self) -> List[str]:
        names = ["logits"]
        for i in range(len(self.cache_names) // 2):
            names += ["k%d_out" % i, "v%d_out" % i]
        return names


def _rope(g, x, cos, sin, dim):
    """HF rotate_half 形式的 RoPE。x: [B,H,S,hd]，cos/sin: [1,1,S,hd]。"""
    half = dim // 2
    x1 = g.slice(x, dim=-1, start=0, stop=half)
    x2 = g.slice(x, dim=-1, start=half, stop=dim)
    rot = g.concat(g.neg(x2), x1, axis=-1)
    return g.add(g.mul(x, cos), g.mul(rot, sin))


def build_llama_graph(cfg: LlamaConfig, batch: int = 1, seq: int = 1,
                      kv_len: Optional[int] = None,
                      quant: Optional[str] = None) -> LlamaGraph:
    """构建 Llama 前向图；``kv_len`` 缺省等于 ``seq``（空 cache）。

    ``quant="int8"`` 时，attention/MLP 的线性层改走 ``linear_i8``
    （权重以 int8 ``[in,out]`` + 逐列 scale ``[out]`` 进入图）；``None`` 或
    ``"int4"``（宿主侧已反量化成 f32）走普通 ``matmul``。
    """
    af = import_af()
    from aetherflow.ir.types import f32, i32

    batch = int(batch)
    seq = int(seq)
    kv_len = int(kv_len) if kv_len is not None else seq
    if batch < 1 or seq < 1:
        raise ValueError("batch 与 seq 必须为正，得到 %d / %d" % (batch, seq))
    if kv_len < seq:
        raise ValueError("kv_len(%d) 不能小于 seq(%d)" % (kv_len, seq))
    if quant not in (None, "int8"):
        raise ValueError("graph_llama 只接受 quant=None/int8，得到 %r" % (quant,))

    E = int(cfg.hidden_size)
    H = int(cfg.num_heads)
    KH = int(cfg.num_kv_heads)
    hd = int(cfg.head_dim)
    V = int(cfg.vocab_size)
    n_layers = int(cfg.num_layers)
    rep = H // KH
    eps = float(cfg.rms_norm_eps)
    bias = bool(cfg.attention_bias)
    mlp_bias = bool(cfg.mlp_bias)

    g = af.Graph("llama_b%d_s%d_kv%d" % (batch, seq, kv_len))

    weight_names: List[str] = []
    weight_shapes: Dict[str, Tuple[int, ...]] = {}

    def weight(name: str, shape: Tuple[int, ...]):
        weight_names.append(name)
        weight_shapes[name] = tuple(int(d) for d in shape)
        return g.input(name, f32[weight_shapes[name]])

    def affine(x, base: str, in_dim: int, out_dim: int, bias_val=None):
        """线性层：INT8 走 ``linear_i8``，否则预转置权重 + matmul。"""
        base = "w." + base
        if quant == "int8":
            from aetherflow.ir.types import i8
            qn, sn = base + ".q", base + ".scale"
            weight_names.extend([qn, sn])
            weight_shapes[qn] = (int(in_dim), int(out_dim))
            weight_shapes[sn] = (int(out_dim),)
            qw = g.input(qn, i8[weight_shapes[qn]])
            sc = g.input(sn, f32[weight_shapes[sn]])
            args = [x, qw, sc]
            if bias_val is not None:
                args.append(bias_val)
            return g.linear_i8(*args)
        w = weight(base + ".weight", (int(in_dim), int(out_dim)))
        out = g.matmul(x, w)
        if bias_val is not None:
            out = g.add(out, bias_val)
        return out

    ids = g.input("ids", i32[(batch, seq)])
    cos = g.input("cos", f32[(seq, hd)])
    sin = g.input("sin", f32[(seq, hd)])
    mask = g.input("mask", f32[(1, 1, seq, kv_len)])
    # 广播到注意力头：cos/sin 只沿序列轴变化
    cos4 = g.reshape(cos, shape=(1, 1, seq, hd))
    sin4 = g.reshape(sin, shape=(1, 1, seq, hd))

    tok_emb = weight("w.tok_emb.weight", (V, E))
    x = g.embedding(tok_emb, ids)                      # [B,S,E]

    cache_names: List[str] = []
    new_kv: List[Tuple[object, object]] = []

    hist = kv_len - seq
    for i in range(n_layers):
        p = "layers.%d." % i
        ln1 = weight("w." + p + "ln1.weight", (E,))
        ln2 = weight("w." + p + "ln2.weight", (E,))
        if bias:
            bq = weight("w." + p + "attn.q_proj.bias", (H * hd,))
            bk = weight("w." + p + "attn.k_proj.bias", (KH * hd,))
            bv = weight("w." + p + "attn.v_proj.bias", (KH * hd,))
            bo = weight("w." + p + "attn.o_proj.bias", (E,))
        if mlp_bias:
            bg = weight("w." + p + "mlp.gate.bias", (int(cfg.intermediate_size),))
            bu = weight("w." + p + "mlp.up.bias", (int(cfg.intermediate_size),))
            bd = weight("w." + p + "mlp.down.bias", (E,))

        h = g.rmsnorm(x, ln1, axes=(-1,), eps=eps)
        q = affine(h, p + "attn.q_proj", E, H * hd, bq if bias else None)
        k = affine(h, p + "attn.k_proj", E, KH * hd, bk if bias else None)
        v = affine(h, p + "attn.v_proj", E, KH * hd, bv if bias else None)

        # [B,S,H*hd] -> [B,H,S,hd]
        qh = g.transpose(g.reshape(q, shape=(batch, seq, H, hd)), perm=(0, 2, 1, 3))
        kh = g.transpose(g.reshape(k, shape=(batch, seq, KH, hd)), perm=(0, 2, 1, 3))
        vh = g.transpose(g.reshape(v, shape=(batch, seq, KH, hd)), perm=(0, 2, 1, 3))
        qh = _rope(g, qh, cos4, sin4, hd)
        kh = _rope(g, kh, cos4, sin4, hd)

        # 历史 cache 以图输入进入：宽度 KV-S（可以为 0）
        k_old = g.input("k%d" % i, f32[(batch, KH, hist, hd)])
        v_old = g.input("v%d" % i, f32[(batch, KH, hist, hd)])
        cache_names += ["k%d" % i, "v%d" % i]
        k_all = g.concat(k_old, kh, axis=2)            # [B,KH,KV,hd]
        v_all = g.concat(v_old, vh, axis=2)
        new_kv.append((k_all, v_all))

        if rep > 1:
            k_att = g.reshape(k_all, shape=(batch, KH, 1, kv_len, hd))
            k_att = g.broadcast_to(k_att, shape=(batch, KH, rep, kv_len, hd))
            k_att = g.reshape(k_att, shape=(batch, H, kv_len, hd))
            v_att = g.reshape(v_all, shape=(batch, KH, 1, kv_len, hd))
            v_att = g.broadcast_to(v_att, shape=(batch, KH, rep, kv_len, hd))
            v_att = g.reshape(v_att, shape=(batch, H, kv_len, hd))
        else:
            k_att, v_att = k_all, v_all

        ctx = g.attention(qh, k_att, v_att, mask,
                          scale=1.0 / math.sqrt(hd), dropout=0.0)
        ctx = g.reshape(g.transpose(ctx, perm=(0, 2, 1, 3)),
                        shape=(batch, seq, H * hd))
        attn_out = affine(ctx, p + "attn.o_proj", H * hd, E,
                          bo if bias else None)
        x = g.add(x, attn_out)

        h2 = g.rmsnorm(x, ln2, axes=(-1,), eps=eps)
        F = int(cfg.intermediate_size)
        gate = affine(h2, p + "mlp.gate", E, F,
                      bg if mlp_bias else None)
        up = affine(h2, p + "mlp.up", E, F,
                    bu if mlp_bias else None)
        ff = affine(g.mul(g.silu(gate), up), p + "mlp.down", F, E,
                    bd if mlp_bias else None)
        x = g.add(x, ff)

    ln_final = weight("w.ln_final.weight", (E,))
    x = g.rmsnorm(x, ln_final, axes=(-1,), eps=eps)

    if cfg.tie_word_embeddings:
        head = g.transpose(tok_emb, perm=(1, 0))       # [E,V]
    else:
        head = weight("w.out_head.weight", (E, V))

    last = g.slice(x, dim=1, start=seq - 1, stop=seq)  # [B,1,E]
    logits = g.reshape(g.matmul(last, head), shape=(batch, V))
    g.output(logits, "logits")

    for i, (k_all, v_all) in enumerate(new_kv):
        g.output(k_all, "k%d_out" % i)
        g.output(v_all, "v%d_out" % i)

    g.seal()
    return LlamaGraph(graph=g, cfg=cfg, batch=batch, seq=seq, kv_len=kv_len,
                      weight_names=weight_names, weight_shapes=weight_shapes,
                      cache_names=cache_names)


# --------------------------------------------------------------------------
# 宿主侧：权重、mask、cache 补齐
# --------------------------------------------------------------------------


def flat_weights(model, quant: Optional[str] = None) -> Dict[str, np.ndarray]:
    """把 torch 模型参数摊平成图输入，线性权重预转置 [in, out]。

    ``named_parameters`` 会自动去重共享参数（tie_word_embeddings 时
    ``out_head.weight`` 就是 ``tok_emb.weight`` 本身），所以这里按 tie 与否
    决定是否补 ``w.out_head.weight``。

    量化模块单独处理：
    - ``quant="int8"`` 且权重是 INT8：喂 ``.q``（int8，[in,out]）与
      ``.scale``（[out]），图里走 ``linear_i8``；
    - 其余情况（INT4 / 图不支持 int8）：宿主侧反量化成 f32 再喂，
      图结构不变。
    """
    import torch.nn as nn

    from ..lowbit import Int4WeightLinear, Int8WeightLinear

    out: Dict[str, np.ndarray] = {}
    handled = set()
    for base, m in model.named_modules():
        if isinstance(m, Int8WeightLinear):
            if quant == "int8":
                q = m.weight.detach().to("cpu")
                out["w." + base + ".q"] = np.ascontiguousarray(q.numpy().T)
                out["w." + base + ".scale"] = m.scale.detach().to(
                    "cpu", torch.float32).numpy().copy()
            else:
                w = m.dequantized_weight().detach().to("cpu", torch.float32)
                out["w." + base + ".weight"] = np.ascontiguousarray(w.numpy().T)
        elif isinstance(m, Int4WeightLinear):
            w = m.dequantized_weight().detach().to("cpu", torch.float32)
            out["w." + base + ".weight"] = np.ascontiguousarray(w.numpy().T)
        else:
            continue
        if m.bias is not None:
            out["w." + base + ".bias"] = m.bias.detach().to(
                "cpu", torch.float32).numpy().copy()
        handled.update((base + ".weight", base + ".scale", base + ".bias"))

    linear = {name + ".weight" for name, m in model.named_modules()
              if isinstance(m, nn.Linear)}
    for name, p in model.named_parameters():
        if name in handled:
            continue
        arr = p.detach().to("cpu", dtype=torch.float32).numpy()
        if name in linear:
            arr = np.ascontiguousarray(arr.T)
        out["w." + name] = arr
    return out


def causal_mask(seq: int, kv_len: int, hist: int) -> np.ndarray:
    """加性因果掩码 [1,1,S,KV]。

    ``hist`` 是本次喂入之前已有的 token 数。cache 会被补齐到桶宽，且补齐的零
    落在**尾部**（真实数据从 0 开始），所以图内列 j 的绝对位置是
    ``j - pad``，其中 ``pad = KV - S - hist`` 是尾部零的个数。query i 的绝对
    位置是 ``hist + i``，因此允许区间为 ``pad <= j <= pad + hist + i``。
    """
    pad = kv_len - seq - hist
    if pad < 0:
        raise ValueError("kv_len(%d) 小于 hist+seq(%d)" % (kv_len, hist + seq))
    i = np.arange(seq)[:, None]
    j = np.arange(kv_len)[None, :]
    allow = (j >= pad) & (j <= (pad + hist + i))
    bias = np.where(allow, 0.0, -1e9).astype(np.float32)
    return bias.reshape(1, 1, seq, kv_len)


def pad_cache(entry: Dict[str, np.ndarray], width: int) -> Tuple[np.ndarray, np.ndarray]:
    """把真实长度的 k/v **右对齐**补齐到 ``width``（前部补零）。

    前部补零让图内列 j 的绝对位置恒为 ``j - pad``：mask 只需要一个偏移量，
    不必区分「尾部补齐」和「真实历史」两段。
    """
    k = entry["k"]
    v = entry["v"]
    cur = k.shape[2]
    if cur == width:
        return k, v
    if cur > width:
        raise ValueError("cache 实际长度 %d 超过图宽度 %d" % (cur, width))
    kp = np.zeros((k.shape[0], k.shape[1], width, k.shape[3]), dtype=np.float32)
    vp = np.zeros((v.shape[0], v.shape[1], width, v.shape[3]), dtype=np.float32)
    if cur:
        kp[:, :, width - cur:] = k
        vp[:, :, width - cur:] = v
    return kp, vp
