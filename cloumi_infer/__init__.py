"""CloumiInfer：Cloumi Helix 模型的独立推理框架。

只依赖 torch / numpy（服务端额外需要 fastapi+uvicorn），不依赖 Nucleus 训练代码。
"""

from .config import ModelConfig
from .engine import InferenceEngine, GenerationResult
from .llama import LlamaConfig, LlamaLM
from .model_base import CausalLM, prefill_logits
from .registry import load_model, load_vocab, LoadedModel
from .sampling import SamplingConfig, Sampler, PAD, UNK, SOS, EOS
from .tokenizer import ChineseVocab, ByteVocab, BPEVocab

__version__ = "0.1.0"

__all__ = [
    "ModelConfig",
    "InferenceEngine",
    "GenerationResult",
    "LlamaConfig",
    "LlamaLM",
    "CausalLM",
    "prefill_logits",
    "load_model",
    "load_vocab",
    "LoadedModel",
    "SamplingConfig",
    "Sampler",
    "PAD", "UNK", "SOS", "EOS",
    "ChineseVocab", "ByteVocab", "BPEVocab",
]
