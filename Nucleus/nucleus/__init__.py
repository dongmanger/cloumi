"""Nucleus：省算力（compute-efficient）的语言模型训练框架。

核心理念：用更少的算力达到更高的能力——同样能力算力更省、同样算力能力更强。
不是「专门做小模型」，也不是「专门做嵌入式 / ESP32」；ESP32 / MCU 只是省算力路线上的
一个极致验证平台。第一步用线性注意力替代 softmax 二次注意力作为骨干，后续按规模分层
加入权重绑定 / QAT / 蒸馏（小模型）与 MoE / MLA（大模型），并逐步升级底层张量计算层。

目录按模态拆分为四个子包：
    text       —— 文本（语言模型骨干 + SSM 底层原语）
    multimodal —— 多模态（NucleusLens + NucleusPrism）
    image      —— 生图（NucleusPhoton）
    video      —— 生视频（NucleusWave）
"""
from .text import backend
from .text.nn import LinearAttention
from .text.model import LinearAttentionBlock, LinearAttentionLM
from .text.rwkv import RWKVBlock, RWKVChannelMix, RWKVTimeMix, RWKVLM
from .text.mamba import MambaBlock, MambaSSM, MambaLM
from .text.helix import HelixBlock, HelixSSM, HelixLM
from .multimodal.lens import NucleusLens
from .multimodal.prism import NucleusPrism, Projector
from .image.photon import NucleusPhoton
from .video.wave import NucleusWave
from .text.memory import MemoryStore, augment
from .text.mneme import (MnemeStore, PersonModel, MemoryItem,
                         SOURCE_REMEMBERED, SOURCE_RECONSTRUCTED, SOURCE_INFERRED)
from .text.local import FFLayer, FFNet, FFClassifier
from .text.arith import try_arith
from .text.tau import (model_bytes, step_state_bytes, bottleneck,
                       enable_layer_timing, clear_layer_timing, measure_tau_token, report)

__version__ = "0.6.0"
__all__ = ["backend", "LinearAttention", "LinearAttentionBlock", "LinearAttentionLM",
           "RWKVBlock", "RWKVChannelMix", "RWKVTimeMix", "RWKVLM",
           "MambaBlock", "MambaSSM", "MambaLM",
           "HelixBlock", "HelixSSM", "HelixLM",
           "NucleusLens", "NucleusPrism", "Projector", "NucleusPhoton", "NucleusWave",
           "MemoryStore", "augment",
           "MnemeStore", "PersonModel", "MemoryItem",
           "SOURCE_REMEMBERED", "SOURCE_RECONSTRUCTED", "SOURCE_INFERRED",
           "FFLayer", "FFNet", "FFClassifier", "try_arith"]
