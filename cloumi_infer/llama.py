"""Llama 系通用解码器（HuggingFace 兼容，纯 torch 实现）。

CloumiInfer 原本只有 Helix 骨干。本模块补一条通用 Transformer 路径：
- 结构对齐 HuggingFace Llama：RMSNorm / RoPE / GQA / SwiGLU；
- 与 HelixLM 共享统一推理契约（create_cache / prefill / step / forward），
  因此可以直接被 InferenceEngine 驱动（见 model_base.CausalLM）；
- 内部命名与 HelixLM 对齐（tok_emb / layers / ln_final / out_head），
  便于引擎、量化、C 导出复用同一套遍历逻辑；
- 不依赖 transformers：结构超参来自 config.json，权重来自
  safetensors / GGUF / ONNX initializer（映射见 hf_loader / gguf / onnx_weights）。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# HuggingFace config.json 字段名 -> 本模块字段名（同名的无需列出）
_HF_ALIASES = {
    "num_layers": "num_hidden_layers",
    "num_heads": "num_attention_heads",
    "num_kv_heads": "num_key_value_heads",
    "max_position": "max_position_embeddings",
}


@dataclass
class LlamaConfig:
    """Llama 结构超参；字段名尽量与 HF config.json 语义一致。"""

    vocab_size: int = 32000
    hidden_size: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    intermediate_size: Optional[int] = None
    max_position: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    hidden_act: str = "silu"
    # Qwen3 等模型对每个 head 的 q/k 再做一次 RMSNorm（权重 self_attn.q_norm/k_norm）
    qk_norm: bool = False
    # Mistral / Qwen2 的滑动窗口注意力；None 表示全注意力
    sliding_window: Optional[int] = None
    architectures: tuple = ()

    def __post_init__(self):
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_heads
        if self.intermediate_size is None:
            # HF 权重一定带 intermediate_size；这里只是随机初始化兜底
            self.intermediate_size = 4 * self.hidden_size
        if self.architectures is None:
            self.architectures = ()
        elif not isinstance(self.architectures, tuple):
            self.architectures = tuple(self.architectures)
        if self.rope_scaling == {}:
            self.rope_scaling = None
        if self.sliding_window is not None and int(self.sliding_window) <= 0:
            self.sliding_window = None

    # ---------------------------------------------------------------- 加载

    @classmethod
    def from_dict(cls, raw: dict) -> "LlamaConfig":
        """从 HF config.json 构造；同名优先，其次别名，忽略未知字段。"""
        names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in names}
        for mine, hf_name in _HF_ALIASES.items():
            if mine not in kwargs and hf_name in raw:
                kwargs[mine] = raw[hf_name]
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["architectures"] = list(self.architectures)
        return d

    def signature(self, extra: Optional[dict] = None) -> str:
        """结构指纹：配置不同即签名不同（与 ModelConfig.signature 同风格）。"""
        d = self.to_dict()
        d["architectures"] = sorted(d["architectures"])
        if extra:
            d.update(extra)
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    @property
    def n_rep(self) -> int:
        """GQA 复制倍数（每个 kv head 服务多少个 query head）。"""
        return int(self.num_heads // self.num_kv_heads)


class RMSNorm(nn.Module):
    """RMSNorm：方差与归一化在 float32 中算，避免 fp16/bf16 下精度丢失。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        var = x32.pow(2).mean(dim=-1, keepdim=True)
        x32 = x32 * torch.rsqrt(var + self.eps)
        return (self.weight.float() * x32).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE 预计算。

    支持 rope_scaling：
    - None / {} / linear(factor)      —— 线性插值（位置除以 factor）
    - llama3(factor, low/high_freq)   —— Llama 3 分段波长缩放
    其余类型（dynamic / yarn / longrope 等）显式抛 NotImplementedError，
    避免静默用错误的方式算位置编码。
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.head_dim = int(config.head_dim)
        self.theta = float(config.rope_theta)
        self.scaling = config.rope_scaling
        inv = 1.0 / (
            self.theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", self._scaled(inv), persistent=False)

    def _scaled(self, inv: torch.Tensor) -> torch.Tensor:
        sc = self.scaling
        if not sc:
            return inv
        kind = sc.get("rope_type", sc.get("type", "linear"))
        factor = float(sc.get("factor", 1.0))
        if kind in ("linear", "default"):
            return inv / factor
        if kind == "llama3":
            orig = float(sc.get("original_max_position_embeddings", 8192))
            low = float(sc.get("low_freq_factor", 1.0))
            high = float(sc.get("high_freq_factor", 4.0))
            wavelen = 2.0 * math.pi / inv
            low_wavelen = orig / low
            high_wavelen = orig / high
            new = torch.where(wavelen > low_wavelen, inv / factor, inv)
            smooth = (orig / wavelen - low) / (high - low)
            smoothed = (1.0 - smooth) * inv / factor + smooth * inv
            return torch.where(wavelen < high_wavelen, inv, smoothed)
        raise NotImplementedError(
            f"暂不支持 rope_scaling={kind}（仅 linear / llama3）"
        )

    def forward(self, positions: torch.Tensor):
        """positions [...] 整数 -> (cos, sin)，形状 [...] + [head_dim]（float32）。

        1D（[L]，单序列）与 2D（[B,S]，批内各序列位置不同）都支持；
        连续批处理必须走 2D，否则所有序列会共用同一组位置。
        """
        inv = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = positions.to(torch.float32).unsqueeze(-1) * inv     # [..., hd/2]
        emb = torch.cat([freqs, freqs], dim=-1)                     # [..., hd]
        return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HF 风格旋转：[x1, x2] -> [-x2, x1]（前半/后半分段）。"""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, L, hd]；cos/sin: [L, hd] 或 [B, L, hd]（float32，按 x 精度对齐）。"""
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    else:
        raise ValueError(
            f"cos/sin 形状应为 [L,hd] 或 [B,L,hd]，收到 {tuple(cos.shape)}")
    return x * cos.to(x.dtype) + _rotate_half(x) * sin.to(x.dtype)


class LlamaAttention(nn.Module):
    """因果自注意力（GQA + RoPE + SDPA）。KV 追加写入 caches[l]["k"/"v"]。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads)
        self.head_dim = int(config.head_dim)
        self.n_rep = self.num_heads // self.num_kv_heads
        bias = bool(config.attention_bias)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        # Qwen3：q/k 先过 per-head RMSNorm 再进 RoPE（权重名 self_attn.q_norm/k_norm）
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        self.sliding_window = (None if config.sliding_window is None
                               else int(config.sliding_window))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: Optional[dict] = None) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if cache is not None:
            prev_k, prev_v = cache.get("k"), cache.get("v")
            if cache.get("cap") is not None:
                # 静态 KV：预分配 [B, hkv, cap, hd]，本步原地写入 pos 位置。
                # 位置用 0 维张量 pos_t 而不是 Python int，形状与常量都不随
                # 步数变化，torch.compile 才能只编译一次并交给 CUDA Graph 重放。
                if cache.get("mask") is not None:
                    raise NotImplementedError(
                        "静态 KV 缓存（kv_capacity）暂不支持批内 padding mask")
                start = cache["pos_t"].to(device=x.device, dtype=torch.long)
                idx = (start.view(1) if S == 1
                       else start + torch.arange(S, device=x.device))
                cache["k"].index_copy_(2, idx, k)
                cache["v"].index_copy_(2, idx, v)
                k, v = cache["k"], cache["v"]
                pos_q = idx
            elif cache.get("paged"):
                # 分页池模式：历史 KV 由 PagedCacheList 每步 gather。先留出本次
                # 新增部分（供 flush 落池），再把历史拼进来参与本次注意力。
                new_k, new_v = k, v
                if prev_k is not None and prev_k.shape[2] > 0:
                    k = torch.cat([prev_k, k], dim=2)
                    v = torch.cat([prev_v, v], dim=2)
                cache["new_k"], cache["new_v"] = new_k, new_v
            else:
                if prev_k is not None and prev_k.shape[2] > 0:
                    k = torch.cat([prev_k, k], dim=2)
                    v = torch.cat([prev_v, v], dim=2)
                cache["k"] = k
                cache["v"] = v
                cache["len"] = k.shape[2]

        kv_len = k.shape[2]
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 因果边界：query i 可看 kv 索引 <= kv_len - S + i。
        # 连续批处理时各序列有效长度不同：cache["mask"]（[B, kv_len] bool，
        # True=有效）屏蔽左侧 padding，保证与单条解码逐位一致。
        # 滑动窗口（Mistral / Qwen2）再限制下界：可见绝对位置 >= pos - W + 1。
        kv_mask = None if cache is None else cache.get("mask")
        window = self.sliding_window
        need_win = window is not None and kv_len > S and kv_len > window
        attn_mask = None
        if cache is not None and cache.get("cap") is not None:
            # 静态路径：mask 形状固定为 [1, 1, S, cap]，未写入区域被屏蔽。
            kj = torch.arange(kv_len, device=x.device)
            mask2d = kj.unsqueeze(0) <= pos_q.unsqueeze(1)
            if window is not None:
                lower = pos_q - int(window) + 1
                mask2d = mask2d & (kj.unsqueeze(0) >= lower.unsqueeze(1))
            attn_mask = mask2d.view(1, 1, S, kv_len)
        elif kv_mask is not None or S > 1 or need_win:
            qi = torch.arange(S, device=x.device)
            kj = torch.arange(kv_len, device=x.device)
            pos_q = (kv_len - S) + qi
            mask2d = kj.unsqueeze(0) <= pos_q.unsqueeze(1)          # [S, kv_len]
            if window is not None:
                lower = pos_q - int(window) + 1
                mask2d = mask2d & (kj.unsqueeze(0) >= lower.unsqueeze(1))
            if kv_mask is not None:
                kv_mask = kv_mask.to(torch.bool)
                if kv_mask.shape[1] < kv_len:      # 新 token 恒有效，右补 True
                    pad = torch.ones(kv_mask.shape[0], kv_len - kv_mask.shape[1],
                                     dtype=torch.bool, device=kv_mask.device)
                    kv_mask = torch.cat([kv_mask, pad], dim=1)
                mask2d = mask2d.unsqueeze(0) & kv_mask[:, None, :]
                attn_mask = mask2d.unsqueeze(1)
            else:
                attn_mask = mask2d.view(1, 1, S, kv_len)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False,
            dropout_p=0.0, scale=1.0 / math.sqrt(self.head_dim))
        out = out.transpose(1, 2).reshape(B, S, self.num_heads * self.head_dim)
        return self.o_proj(out)


class LlamaMLP(nn.Module):
    """SwiGLU 前馈：down(silu(gate(x)) * up(x))。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        bias = bool(config.mlp_bias)
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class LlamaBlock(nn.Module):
    """pre-norm 残差块：x + attn(norm(x))，再 + mlp(norm(x))。"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = LlamaAttention(config)
        self.ln2 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: Optional[dict] = None) -> torch.Tensor:
        h = x + self.attn(self.ln1(x), cos, sin, cache)
        return h + self.mlp(self.ln2(h))


class LlamaLM(nn.Module):
    """Llama 主模型；接口与 HelixLM 对齐，供 InferenceEngine 统一驱动。"""

    # 连续批处理能力：cache 可按 batch 维拼装（位置用 cache["pos"]、
    # padding 用 cache["mask"] 表达）。Helix 的 SSM 状态带标量 pos，不支持。
    supports_batched_decode = True

    def __init__(self, config: LlamaConfig):
        super().__init__()
        act = (config.hidden_act or "silu").lower()
        if act not in ("silu", "swish"):
            raise NotImplementedError(f"暂不支持 hidden_act={config.hidden_act}（仅 silu）")
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = int(config.hidden_size)
        self.num_layers = int(config.num_layers)
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads)
        self.head_dim = int(config.head_dim)

        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaBlock(config) for _ in range(config.num_layers)])
        self.ln_final = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.out_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rotary = RotaryEmbedding(config)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            # 共享同一个 Parameter（而非拷贝）：量化/换精度时两者保持一致
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    # ------------------------------------------------------------ 前向

    def _run(self, ids: torch.Tensor, caches: Optional[list] = None) -> torch.Tensor:
        """ids [B,S] -> logits [B,S,V]；caches 为 None 时按全量前向计算。"""
        if ids.dim() != 2:
            raise ValueError(f"LlamaLM 需要 ids 形状 [B,S]，收到 {tuple(ids.shape)}")
        B, S = ids.shape
        static = bool(caches) and caches[0].get("cap") is not None
        if static:
            # 静态 KV：位置与写入下标都用张量表达，图内形状恒为 [S]。
            # 容量校验放在引擎侧（Python 计数），图内不能有依赖张量值的分支，
            # 否则 CUDA Graph 重放时该分支会被固化在捕获时的结果上。
            positions = caches[0]["pos_t"].to(device=ids.device) + torch.arange(
                S, device=ids.device)
        else:
            # 单序列：位置由 cache 长度推出；批处理：cache["pos"] 给出每序列的
            # 下一位置（[B] 或 [B,S]），由调度器在拼 batch 时写入。
            pos = None if not caches else caches[0].get("pos")
            if pos is not None:
                pos = pos.to(device=ids.device, dtype=torch.long)
                if pos.dim() == 1:
                    # 必须保留 batch 维：否则 [B] 会被 RoPE 当成 [L]，
                    # S==1 时把 query 广播成 [B,H,B,hd]（批处理严重错误）
                    pos = pos.view(-1, 1)
                    if S > 1:
                        pos = pos + torch.arange(S, device=ids.device)
                positions = pos
            else:
                pos0 = 0 if not caches else int(caches[0].get("len", 0))
                positions = torch.arange(pos0, pos0 + S, device=ids.device)
        cos, sin = self.rotary(positions)

        h = self.tok_emb(ids)
        for l, blk in enumerate(self.layers):
            cache = None if caches is None else caches[l]
            h = blk(h, cos, sin, cache)
        logits = self.out_head(self.ln_final(h))
        if static:
            # 各层 cache 共享同一个 pos_t 张量对象，原地推进一次即可。
            # 该 op 在被编译/捕获的函数内部，重放时自动递增。
            caches[0]["pos_t"].add_(S)
        return logits

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self._run(ids, None)

    def prefill(self, ids: torch.Tensor, caches: list) -> torch.Tensor:
        """分块预填充：一次喂入 [B,S]，返回末位置 logits [B,V]。"""
        return self._run(ids, caches)[:, -1, :]

    def step(self, tok: torch.Tensor, caches: list) -> torch.Tensor:
        """单 token 增量解码：tok [B] 或 [B,1] -> logits [B,V]。"""
        if tok.dim() == 1:
            tok = tok.unsqueeze(1)
        return self._run(tok, caches)[:, -1, :]

    # ------------------------------------------------------------ 缓存

    def enable_static_cache(self, batch: int = 1, device=None, dtype=None,
                            capacity: int = 0) -> list:
        """挂载（或复用）模型内的静态 KV 缓存，供 ``step_static`` 使用。

        缓存挂在模块属性上而不是作为函数入参，是为了让 torch.compile /
        CUDA Graph 能真正捕获：作为图输入的张量一旦被原地写入，inductor 会
        判定 "mutated inputs" 并跳过 cudagraph；模块内部状态则可以安全复用。
        形状一致时复用同一份缓存（位置归零，旧数据被因果 mask 屏蔽）。
        """
        if not capacity:
            raise ValueError("enable_static_cache 需要正的 capacity")
        cap = int(capacity)
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else next(self.parameters()).dtype
        cur = getattr(self, "_static_caches", None)
        if (cur is not None and int(cur[0]["cap"]) == cap
                and cur[0]["k"].shape[0] == int(batch)
                and cur[0]["k"].device.type == torch.device(dev).type
                and cur[0]["k"].dtype == dt):
            cur[0]["pos_t"].zero_()
            return cur
        self._static_caches = self.create_cache(
            batch=batch, device=dev, dtype=dt, capacity=cap)
        return self._static_caches

    def step_static(self, token) -> torch.Tensor:
        """用模型内静态 KV 缓存推进一个 token（单序列，供图捕获使用）。"""
        caches = getattr(self, "_static_caches", None)
        if caches is None:
            raise RuntimeError("静态 KV 未挂载，先调用 enable_static_cache()")
        return self.step(token, caches)

    def create_cache(self, batch: int = 1, device=None, dtype=None,
                     capacity: Optional[int] = None) -> list:
        """建立 KV 缓存。

        capacity=None 为默认的动态缓存（每步 ``torch.cat`` 拼接，长度随步数增长）；
        给定 capacity 时预分配 ``[batch, hkv, capacity, hd]`` 并原地写入，形状
        与步数无关，供 torch.compile / CUDA Graph 一次性捕获。
        """
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else next(self.parameters()).dtype
        hd = self.head_dim
        hkv = self.num_kv_heads
        if capacity is None:
            return [
                {"k": torch.zeros(batch, hkv, 0, hd, device=dev, dtype=dt),
                 "v": torch.zeros(batch, hkv, 0, hd, device=dev, dtype=dt),
                 "len": 0}
                for _ in range(self.num_layers)
            ]
        cap = int(capacity)
        if cap <= 0:
            raise ValueError(f"capacity 必须为正整数，收到 {capacity}")
        # 所有层共享同一个位置张量：一次 add_ 推进全部层的写入下标
        pos_t = torch.zeros((), dtype=torch.long, device=dev)
        return [
            {"k": torch.zeros(batch, hkv, cap, hd, device=dev, dtype=dt),
             "v": torch.zeros(batch, hkv, cap, hd, device=dev, dtype=dt),
             "pos_t": pos_t, "cap": cap, "len": 0}
            for _ in range(self.num_layers)
        ]

    def to_half(self) -> "LlamaLM":
        """整体转 fp16（CUDA 上省显存/带宽）；RMSNorm 内部仍按 float32 计算。"""
        if not torch.cuda.is_available():
            raise RuntimeError("fp16 推理需要 CUDA")
        return self.half()
