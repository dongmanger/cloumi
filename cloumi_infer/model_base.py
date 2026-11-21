"""统一因果语言模型契约。

`HelixLM` 与 `LlamaLM` 都满足同一组方法，`InferenceEngine` 因而无需区分架构：

    create_cache(batch, device, dtype) -> list[dict]
    prefill(ids [B,S], caches)         -> logits [B,V]   （可选，缺省逐 token 回退）
    step(tok [B], caches)              -> logits [B,V]
    forward(ids [B,T])                 -> logits [B,T,V]

`prefill` 是**可选能力**：Llama 走整段前向；Helix 在有状态附属模块（memory /
msm / moe / neuromod / engram / delta / frozen_state）时自动回退逐 token，
其余配置下用并行 prefill 并导出 SSM 终态与窗口 KV。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class CausalLM(Protocol):
    """结构协议（仅用于类型提示与文档，不做运行时强制校验）。"""

    vocab_size: int

    def create_cache(self, batch: int = 1, device=None, dtype=None) -> list: ...

    def step(self, tok: torch.Tensor, caches: list) -> torch.Tensor: ...

    def forward(self, ids: torch.Tensor) -> torch.Tensor: ...


def has_native_prefill(model) -> bool:
    """模型是否自带批量 prefill（而不是逐 token 回退）。"""
    return callable(getattr(model, "prefill", None))


def prefill_logits(model, ids: torch.Tensor, caches: list) -> torch.Tensor:
    """喂入 ids [B,S]，返回最后一个位置的 logits [B,V]。

    优先调用模型自带的 `prefill`；没有则逐 token 调 `step`（Helix 的默认路径）。
    """
    if ids.dim() != 2:
        raise ValueError(f"prefill 需要 ids 形状 [B,S]，收到 {tuple(ids.shape)}")
    native = getattr(model, "prefill", None)
    if callable(native):
        return native(ids, caches)

    logits = None
    for i in range(ids.shape[1]):
        logits = model.step(ids[:, i], caches)
    if logits is None:                       # S == 0 的退化情形
        logits = model.step(ids[:, :1].squeeze(1), caches)
    return logits
