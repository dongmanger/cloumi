"""模型结构描述：可序列化、可计算签名，供加载 / 转换 / C 导出共用。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional


@dataclass
class ModelConfig:
    """Helix 模型的全部结构超参（与 HelixLM 构造参数一一对应）。"""

    # ---- 维度 ----
    vocab_size: int = 2200
    embed: int = 128
    layers: int = 4
    max_seq: int = 128
    d_state: int = 16
    n_scales: int = 2
    window: int = 16
    n_heads: int = 4
    expand: int = 1
    qkv_rank: Optional[int] = None

    # ---- 结构开关 ----
    use_engram: bool = False
    engram_slots: int = 1024
    use_hadamard: bool = False
    shared_layers: bool = False
    kv_heads: Optional[int] = None
    use_mla: bool = False
    kv_rank: int = 0
    use_moe: bool = False
    n_experts: int = 8
    moe_top_k: int = 2
    moe_ffn_mult: int = 4
    use_route_gate: bool = False
    frozen_state: bool = False
    state_bits: int = 8
    early_exit_layers: tuple = ()
    use_rope: bool = False
    rope_theta: float = 10000.0
    fuse_window: bool = False
    use_rwkv_cm: bool = False
    use_memory: bool = False
    n_mem_static: int = 64
    n_mem_dyn: int = 64
    mem_stride: int = 8
    n_mem_heads: int = 4
    use_msm: bool = False
    msm_blocks: int = 64
    msm_heads: int = 4
    msm_chunk: int = 64
    use_ssm: bool = True
    use_window: bool = True
    use_neuromod: bool = False
    use_pfc_gate: bool = False
    use_fused: bool = False

    # ---------------------------------------------------------------- 加载

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        """从 ckpt 元数据 / config.json 构造；忽略未知字段，缺失取默认值。"""
        names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in names}
        if "early_exit_layers" in kwargs and kwargs["early_exit_layers"] is not None:
            kwargs["early_exit_layers"] = tuple(kwargs["early_exit_layers"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["early_exit_layers"] = list(self.early_exit_layers)
        return d

    def to_kwargs(self, dropout: float = 0.0) -> dict[str, Any]:
        """转成 HelixLM(...) 构造参数。"""
        d = self.to_dict()
        d["vocab_size"] = d.pop("vocab_size")
        d["num_layers"] = d.pop("layers")
        d["dropout"] = dropout
        d.pop("use_fused")
        return d

    # ---------------------------------------------------------------- 签名

    def signature(self, extra: Optional[dict] = None) -> str:
        """结构指纹：用于 C 后端/权重头的一致性校验（配置不同即签名不同）。"""
        d = self.to_dict()
        d["early_exit_layers"] = sorted(d["early_exit_layers"])
        if extra:
            d.update(extra)
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # ---------------------------------------------------------------- 便捷

    @property
    def d_inner(self) -> int:
        return int(self.expand * self.embed)

    @property
    def num_kv_heads(self) -> int:
        return self.kv_heads or self.n_heads
