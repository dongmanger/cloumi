"""HuggingFace 权重目录加载：config.json + safetensors + tokenizer.json。

HF 的权重名（model.layers.N.self_attn.q_proj.weight 等）与 CloumiInfer 内部
命名（layers.N.attn.q_proj.weight）不同，这里做一次性重命名映射；映射后
结构与 LlamaLM 一一对应，因此不依赖 transformers 也能加载 Llama / Mistral /
Qwen2 等 Llama 系权重。
"""

from __future__ import annotations

import glob
import json
import os
from typing import Optional

import torch

from .llama import LlamaConfig, LlamaLM
from .tokenizer import ByteVocab, HFBPEVocab

# 顶层权重名映射（非逐层）
_HF_TOP = {
    "model.embed_tokens.weight": "tok_emb.weight",
    "model.norm.weight": "ln_final.weight",
    "lm_head.weight": "out_head.weight",
}

# 逐层权重名映射（去掉 model.layers.{i}. 前缀后匹配）
_HF_LAYER = {
    "self_attn.q_proj": "attn.q_proj",
    "self_attn.k_proj": "attn.k_proj",
    "self_attn.v_proj": "attn.v_proj",
    "self_attn.o_proj": "attn.o_proj",
    # Qwen3：per-head q/k RMSNorm
    "self_attn.q_norm": "attn.q_norm",
    "self_attn.k_norm": "attn.k_norm",
    "input_layernorm": "ln1",
    "post_attention_layernorm": "ln2",
    "mlp.gate_proj": "mlp.gate",
    "mlp.up_proj": "mlp.up",
    "mlp.down_proj": "mlp.down",
}

# HF 会存但推理不需要的权重（RoPE inv_freq 由 rope_theta 现算）
_HF_SKIP_SUFFIX = ("rotary_emb.inv_freq",)


def hf_key_to_internal(key: str):
    """HF 权重名 -> 内部权重名。返回 (新名, 是否应跳过)；无映射时原样返回。"""
    if key.endswith(_HF_SKIP_SUFFIX):
        return key, True
    if key in _HF_TOP:
        return _HF_TOP[key], False
    if key.startswith("model.layers."):
        parts = key.split(".")
        if len(parts) > 3:
            try:
                idx = int(parts[2])
            except ValueError:
                return key, False
            rest = ".".join(parts[3:])
            for hf_prefix, mine in _HF_LAYER.items():
                if rest.startswith(hf_prefix + "."):
                    return f"layers.{idx}.{mine}{rest[len(hf_prefix):]}", False
    return key, False


def map_hf_state_dict(state: dict):
    """重命名整份 state_dict。返回 (mapped, skipped, unexpected)。

    skipped 是明确可忽略的键；unexpected 是既没映射也不是已知可忽略的键，
    调用方据此报错，避免静默丢权重。
    """
    mapped, skipped, unexpected = {}, [], []
    for k, v in state.items():
        new_key, skip = hf_key_to_internal(k)
        if skip:
            skipped.append(k)
        elif new_key != k or k in _HF_TOP.values():
            mapped[new_key] = v
        else:
            unexpected.append(k)
    return mapped, skipped, unexpected


def _resolve_dtype(dtype: str, state: Optional[dict] = None):
    dtype = (dtype or "float32").lower()
    if dtype == "auto" and state:
        return next(iter(state.values())).dtype
    table = {"float32": torch.float32, "fp32": torch.float32,
             "float16": torch.float16, "fp16": torch.float16,
             "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if dtype not in table:
        raise ValueError(f"未知 dtype={dtype}（可用 float32/float16/bfloat16/auto）")
    return table[dtype]


def _load_safetensors(path: str) -> dict:
    try:
        from safetensors.torch import load_file
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "读取 HF safetensors 需要安装 safetensors：pip install .[hf]") from e
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        single = os.path.join(path, "pytorch_model.bin")
        if os.path.isfile(single):
            return torch.load(single, map_location="cpu", weights_only=True)
        raise FileNotFoundError(f"目录下没有 *.safetensors / pytorch_model.bin: {path}")
    state = {}
    for f in files:                       # 多分片：合并为一份
        state.update(load_file(f))
    return state


def _load_hf_vocab(path: str):
    tok_json = os.path.join(path, "tokenizer.json")
    if os.path.isfile(tok_json):
        return HFBPEVocab.from_tokenizer_json(tok_json)
    print(f"[cloumi-infer] 未找到 tokenizer.json，回退 ByteVocab：{path}")
    return ByteVocab()


def load_hf_model(path: str, dtype: str = "float32", device: str = "cpu"):
    """加载 HF 权重目录，返回 LoadedModel（延迟导入避免与 registry 循环依赖）。"""
    from .registry import LoadedModel

    if os.path.isfile(path) and path.endswith("config.json"):
        path = os.path.dirname(path)
    cfg_path = os.path.join(path, "config.json") if os.path.isdir(path) else path
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"缺少 config.json: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)

    cfg = LlamaConfig.from_dict(raw)
    state = _load_safetensors(path)
    state, skipped, unexpected = map_hf_state_dict(state)
    if unexpected:
        raise RuntimeError(f"HF 权重存在无法映射的字段: {unexpected[:5]}")
    # Qwen3 的 config.json 没有 qk_norm 开关，靠权重里是否存在 q_norm/k_norm 判定
    if any(k.endswith(("attn.q_norm.weight", "attn.k_norm.weight")) for k in state):
        cfg.qk_norm = True

    model = LlamaLM(cfg)
    target = _resolve_dtype(dtype, state)
    state = {k: v.to(target) for k, v in state.items()}
    missing, extra = model.load_state_dict(state, strict=False)
    if cfg.tie_word_embeddings and "out_head.weight" not in state:
        # HF 对 tied 模型通常不存 lm_head.weight，共享 tok_emb 即正确
        missing = [m for m in missing if m != "out_head.weight"]
    if missing:
        raise RuntimeError(f"权重缺少字段: {missing[:5]}")
    if extra:
        raise RuntimeError(f"权重存在多余字段: {extra[:5]}")
    model = model.to(device=device, dtype=target).eval()

    vocab = _load_hf_vocab(path)
    meta = {
        "format": "hf",
        "architectures": list(cfg.architectures),
        "skipped_keys": skipped,
        "source": path,
    }
    return LoadedModel(model, vocab, cfg, path, cfg.vocab_size, meta=meta)
