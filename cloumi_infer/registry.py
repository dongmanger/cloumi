"""模型加载：兼容 train.py 保存的 .pt 与自描述目录。

.pt 由 train.py save_checkpoint 产生，元数据含全部结构超参；
自描述目录形如：model_dir/{config.json, model.pt|model.safetensors, *.vocab.json}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import torch

from .config import ModelConfig
from .helix import HelixLM
from .tokenizer import BPEVocab, ByteVocab, ChineseVocab


@dataclass
class LoadedModel:
    model: HelixLM
    vocab: object
    config: ModelConfig
    path: str
    vocab_size: int
    meta: dict = field(default_factory=dict)   # ckpt 顶层元数据（extra_chars 等）


def load_vocab(path: str):
    """从 .vocab.json 加载词表（type 字段区分 byte/bpe/char）。"""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    kind = meta.get("type")
    if kind == "byte":
        return ByteVocab.from_vocab_file(path)
    if kind == "bpe":
        return BPEVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


def _find_vocab(model_path: str, explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    candidates = [
        model_path + ".vocab.json",
        os.path.join(os.path.dirname(model_path), "vocab.json"),
        os.path.join(os.path.dirname(model_path), "tokenizer.json"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def _load_safetensors(path: str) -> dict:
    try:
        from safetensors.torch import load_file
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("读取 safetensors 需要安装 safetensors：pip install .[convert]") from e
    return load_file(path)


def load_model(path: str, vocab_path: Optional[str] = None,
               device: str = "cpu") -> LoadedModel:
    """加载模型，按扩展名/配置自动探测格式。

    - 目录：HF config.json（model_type 存在、无 Helix 的 model 键）→ hf_loader；
      否则按 CloumiInfer 自描述目录处理。
    - 文件：.gguf → gguf；.onnx → onnx_weights；.pt/.bin → 训练 ckpt。
    """
    if os.path.isdir(path):
        cfg_path = os.path.join(path, "config.json")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"目录缺少 config.json: {path}")
        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
        if "model" not in raw and "model_type" in raw and "hidden_size" in raw:
            from .hf_loader import load_hf_model
            return load_hf_model(path, device=device)
        config = ModelConfig.from_dict(raw.get("model", raw))
        weights = raw.get("weights", "model.pt")
        weight_path = os.path.join(path, weights)
        ckpt = {}
        if weight_path.endswith(".safetensors"):
            state = _load_safetensors(weight_path)
        else:
            ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt)
        model = HelixLM(**config.to_kwargs())
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"权重缺少字段: {missing[:5]}")
        if unexpected:
            raise RuntimeError(f"权重存在多余字段: {unexpected[:5]}")
        model = model.to(device)
        tok = raw.get("tokenizer")
        if tok and not os.path.isabs(tok):
            tok = os.path.join(path, tok)
        vocab_file = vocab_path or tok
        if not vocab_file or not os.path.isfile(vocab_file):
            vocab_file = _find_vocab(weight_path, vocab_path)
        vocab = load_vocab(vocab_file) if vocab_file else ByteVocab()
        extra = {k: v for k, v in ckpt.items() if k not in ("state_dict", "meta")}
        return LoadedModel(model, vocab, config, path, config.vocab_size,
                           meta={**(ckpt.get("meta") or {}), **extra})

    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    lower = path.lower()
    if lower.endswith(".gguf"):
        from .gguf import load_gguf_model
        return load_gguf_model(path, device=device)
    if lower.endswith(".onnx"):
        from .onnx_weights import load_onnx_model
        return load_onnx_model(path, device=device)

    # 本地可信 ckpt 才使用 weights_only=False（含 pickled 优化器状态）
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" not in ckpt:
        raise ValueError(f"不是有效的 checkpoint（缺 state_dict）: {path}")

    # 同目录 config.json 可显式覆盖 ckpt 元数据（补旧版 ckpt 缺失的开关）
    # 部分 ckpt（Kernifer SFT）把结构超参放在顶层 meta 子字典里
    meta = dict(ckpt.get("meta") or ckpt)
    side_cfg = os.path.join(os.path.dirname(path), "config.json")
    if os.path.isfile(side_cfg):
        with open(side_cfg, encoding="utf-8") as f:
            side = json.load(f)
        meta.update(side.get("model", side))

    config = ModelConfig.from_dict(meta)
    model = HelixLM.from_checkpoint(path, device=None)
    # 若旁路 config 与 ckpt 不一致，重建模型
    ckpt_cfg = ModelConfig.from_dict(ckpt.get("meta") or ckpt)
    if config.signature() != ckpt_cfg.signature():
        model = HelixLM(**config.to_kwargs())
        model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

    vocab_file = _find_vocab(path, vocab_path)
    if vocab_file:
        vocab = load_vocab(vocab_file)
    else:
        print(f"[cloumi-infer] 未找到词表文件，回退 ByteVocab：{path}")
        vocab = ByteVocab()

    return LoadedModel(model, vocab, config, path, config.vocab_size)
