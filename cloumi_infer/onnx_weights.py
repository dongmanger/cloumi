"""ONNX 权重源：只解析 initializer，不执行 ONNX Runtime。

用途：把 ONNX 文件当作「权重容器」，配合 LlamaLM 在 CloumiInfer 自己的
后端（torch / AetherFlow）上推理。要求导出方（如 optimum）保留 HF 权重名
与 [out, in] 布局；结构超参优先取同目录 config.json，缺失时按张量形状推断。
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch

from .hf_loader import map_hf_state_dict
from .llama import LlamaConfig, LlamaLM
from .tokenizer import ByteVocab, HFBPEVocab

_DEFAULT_HEAD_DIM = 128


def _infer_config(state: dict, path: str) -> LlamaConfig:
    side = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    if os.path.isfile(side):
        with open(side, encoding="utf-8") as f:
            return LlamaConfig.from_dict(json.load(f))

    emb = state.get("tok_emb.weight")
    if emb is None:
        raise ValueError("ONNX 缺少 tok_emb.weight（或未提供 config.json），无法推断结构")
    vocab_size, hidden = emb.shape
    layers = [int(k.split(".")[1]) for k in state if k.startswith("layers.")]
    num_layers = max(layers) + 1 if layers else 0
    q_out = state[f"layers.0.attn.q_proj.weight"].shape[0]
    k_out = state[f"layers.0.attn.k_proj.weight"].shape[0]
    inter = state.get("layers.0.mlp.gate.weight")
    head_dim = _DEFAULT_HEAD_DIM if q_out % _DEFAULT_HEAD_DIM == 0 else hidden
    if q_out % head_dim:
        raise ValueError(f"无法从 q_proj 输出维度 {q_out} 推断 head_dim，请提供 config.json")
    print("[cloumi-infer] ONNX 缺少 config.json，按张量形状推断结构"
          f"（head_dim={head_dim}），建议补 sidecar config.json")
    return LlamaConfig(
        vocab_size=int(vocab_size), hidden_size=int(hidden), num_layers=num_layers,
        num_heads=int(q_out // head_dim), num_kv_heads=int(k_out // head_dim),
        head_dim=int(head_dim),
        intermediate_size=int(inter.shape[0]) if inter is not None else None,
        max_position=4096,
    )


def _load_onnx_vocab(path: str):
    tok_json = os.path.join(os.path.dirname(os.path.abspath(path)), "tokenizer.json")
    if os.path.isfile(tok_json):
        return HFBPEVocab.from_tokenizer_json(tok_json)
    print(f"[cloumi-infer] ONNX 目录无 tokenizer.json，回退 ByteVocab：{path}")
    return ByteVocab()


def load_onnx_model(path: str, device: str = "cpu", dtype: str = "float32"):
    """读取 ONNX initializer → 映射成 Llama 权重 → 构建 LlamaLM。"""
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("读取 ONNX 需要安装 onnx：pip install .[onnx]") from e

    from .registry import LoadedModel

    proto = onnx.load(path, load_external_data=False)
    base = os.path.dirname(os.path.abspath(path))
    state = {}
    for init in proto.graph.initializer:
        arr = np.asarray(numpy_helper.to_array(init, base_dir=base))
        key = init.name
        if key.endswith("rotary_emb.inv_freq"):
            continue
        # np 数组可能不可写，复制一份再转 torch（避免共享只读内存）
        state[key] = torch.from_numpy(np.array(arr, copy=True))
    state, skipped, unexpected = map_hf_state_dict(state)
    if unexpected:
        raise RuntimeError(f"ONNX 权重存在无法映射的字段: {unexpected[:5]}")

    cfg = _infer_config(state, path)
    target = {"float32": torch.float32, "float16": torch.float16,
              "bfloat16": torch.bfloat16}.get(dtype)
    if target is None:
        raise ValueError(f"未知 dtype={dtype}")
    state = {k: v.to(target) for k, v in state.items()}

    model = LlamaLM(cfg)
    missing, extra = model.load_state_dict(state, strict=False)
    if cfg.tie_word_embeddings and "out_head.weight" not in state:
        missing = [m for m in missing if m != "out_head.weight"]
    if missing:
        raise RuntimeError(f"ONNX 权重缺少字段: {missing[:5]}")
    if extra:
        raise RuntimeError(f"ONNX 权重存在多余字段: {extra[:5]}")
    model = model.to(device=device, dtype=target).eval()

    meta = {"format": "onnx", "skipped_keys": skipped, "source": path}
    return LoadedModel(model, _load_onnx_vocab(path), cfg, path, cfg.vocab_size, meta=meta)
