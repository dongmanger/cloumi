"""权重格式转换：train.py 的 .pt ↔ 自描述目录。

自描述目录结构：
    model_dir/
    ├── config.json      # 结构超参 + 权重文件名 + 签名
    ├── model.pt         # 或 model.safetensors
    └── tokenizer.json   # 词表（原 .vocab.json 内容）
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

import torch

from .config import ModelConfig
from .tokenizer import ByteVocab

FORMAT = "cloumi-infer/1"


def _read_ckpt(path: str) -> dict:
    """读取 ckpt；兼容纯 state_dict（自描述目录里的 model.pt）。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt
    if isinstance(ckpt, dict) and ckpt and all(
            isinstance(v, torch.Tensor) for v in ckpt.values()):
        return {"state_dict": ckpt}
    raise ValueError(f"不是有效的 checkpoint（缺 state_dict）: {path}")


def _find_vocab(src: str, explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    for p in (src + ".vocab.json",
              os.path.join(os.path.dirname(src), "vocab.json"),
              os.path.join(os.path.dirname(src), "tokenizer.json")):
        if os.path.isfile(p):
            return p
    return None


def _save_state(state: dict, path: str) -> None:
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import save_file
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("导出 safetensors 需要安装：pip install .[convert]") from e
        save_file({k: v.contiguous() for k, v in state.items()}, path)
    else:
        torch.save(state, path)


def convert_to_dir(src: str, out_dir: str, vocab_path: Optional[str] = None,
                   safetensors: bool = False) -> dict:
    """把 .pt 转成自描述目录，返回写出的 config.json 内容。"""
    # 源也可以是目录：先规范化为 ckpt 语义
    if os.path.isdir(src):
        cfg_path = os.path.join(src, "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
        cfg = ModelConfig.from_dict(raw.get("model", raw))
        weights = os.path.join(src, raw.get("weights", "model.pt"))
        if weights.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(weights)
        else:
            state = _read_ckpt(weights)["state_dict"]
        vocab_src = vocab_path or raw.get("tokenizer")
        if vocab_src and not os.path.isabs(vocab_src):
            vocab_src = os.path.join(src, vocab_src)
        vocab_src = _find_vocab(weights, vocab_src)
    else:
        ckpt = _read_ckpt(src)
        cfg = ModelConfig.from_dict(ckpt)
        side = os.path.join(os.path.dirname(src), "config.json")
        if os.path.isfile(side):
            with open(side, encoding="utf-8") as f:
                meta = json.load(f)
            cfg = ModelConfig.from_dict({**ckpt, **meta.get("model", meta)})
        state = ckpt["state_dict"]
        vocab_src = _find_vocab(src, vocab_path)

    os.makedirs(out_dir, exist_ok=True)
    weights_name = "model.safetensors" if safetensors else "model.pt"
    _save_state(state, os.path.join(out_dir, weights_name))

    tokenizer_name = "tokenizer.json"
    if vocab_src and os.path.isfile(vocab_src):
        shutil.copyfile(vocab_src, os.path.join(out_dir, tokenizer_name))
    else:
        ByteVocab().save_vocab(os.path.join(out_dir, tokenizer_name))
        print(f"[convert] 未找到词表，写入字节词表兜底：{os.path.join(out_dir, tokenizer_name)}")

    payload = {
        "format": FORMAT,
        "model": cfg.to_dict(),
        "weights": weights_name,
        "tokenizer": tokenizer_name,
        "signature": cfg.signature(),
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def convert_to_pt(src_dir: str, out_pt: str,
                  vocab_path: Optional[str] = None) -> str:
    """把自描述目录还原成 train.py 兼容的 .pt（顶层结构超参 + state_dict）。"""
    cfg_path = os.path.join(src_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"目录缺少 config.json: {src_dir}")
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    cfg = ModelConfig.from_dict(raw.get("model", raw))
    weights = os.path.join(src_dir, raw.get("weights", "model.pt"))
    if weights.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(weights)
    else:
        state = _read_ckpt(weights)["state_dict"]

    # 与 train.py save_checkpoint 的元数据布局保持一致
    ckpt = cfg.to_dict()
    ckpt["state_dict"] = state

    vocab = vocab_path or raw.get("tokenizer")
    if vocab and not os.path.isabs(vocab):
        vocab = os.path.join(src_dir, vocab)
    if vocab and os.path.isfile(vocab):
        dst_vocab = out_pt + ".vocab.json"
        if os.path.abspath(vocab) != os.path.abspath(dst_vocab):
            shutil.copyfile(vocab, dst_vocab)

    os.makedirs(os.path.dirname(os.path.abspath(out_pt)), exist_ok=True)
    torch.save(ckpt, out_pt)
    return out_pt
