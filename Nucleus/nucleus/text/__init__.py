"""Nucleus 文本方向：语言模型骨干（Helix / RWKV / Mamba / 线性注意力）+ SSM 底层原语。

这里是整个框架的地基：backend / scan / mamba / ssm_fused / nn 等共享底层原语
归入本包，多模态 / 生图 / 生视频都从 `..text` 导入。
"""
from . import backend
from .nn import LinearAttention
from .model import LinearAttentionBlock, LinearAttentionLM
from .rwkv import RWKVBlock, RWKVChannelMix, RWKVTimeMix, RWKVLM
from .mamba import MambaBlock, MambaSSM, MambaLM
from .helix import HelixBlock, HelixSSM, HelixLM
from .memory import MemoryStore, augment
from .mneme import (MnemeStore, PersonModel, MemoryItem,
                    SOURCE_REMEMBERED, SOURCE_RECONSTRUCTED, SOURCE_INFERRED)
from .local import FFLayer, FFNet, FFClassifier
from .arith import try_arith
from .tau import (model_bytes, step_state_bytes, bottleneck,
                  enable_layer_timing, clear_layer_timing, measure_tau_token, report)

__all__ = ["backend", "LinearAttention", "LinearAttentionBlock", "LinearAttentionLM",
           "RWKVBlock", "RWKVChannelMix", "RWKVTimeMix", "RWKVLM",
           "MambaBlock", "MambaSSM", "MambaLM",
           "HelixBlock", "HelixSSM", "HelixLM",
           "MemoryStore", "augment",
           "MnemeStore", "PersonModel", "MemoryItem",
           "SOURCE_REMEMBERED", "SOURCE_RECONSTRUCTED", "SOURCE_INFERRED",
           "FFLayer", "FFNet", "FFClassifier", "try_arith",
           "model_bytes", "step_state_bytes", "bottleneck",
           "enable_layer_timing", "clear_layer_timing", "measure_tau_token", "report"]
