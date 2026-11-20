"""权重格式转换：.pt ↔ 自描述目录，加载后输出必须完全一致。"""

import json

import torch

from cloumi_infer.convert import convert_to_dir, convert_to_pt
from cloumi_infer.engine import InferenceEngine
from cloumi_infer.helix import HelixLM
from cloumi_infer.registry import load_model
from cloumi_infer.sampling import SamplingConfig
from cloumi_infer.tokenizer import ByteVocab


def _ckpt(tmp_path):
    torch.manual_seed(1)
    m = HelixLM(vocab_size=260, embed=32, num_layers=2, max_seq=16,
                dropout=0.0, d_state=8, window=8, n_heads=2)
    ckpt = {
        "state_dict": m.state_dict(),
        "vocab_size": 260, "embed": 32, "layers": 2, "max_seq": 16,
        "d_state": 8, "window": 8, "n_heads": 2,
        "optimizer": None,  # 训练专用字段，转换时应丢弃
    }
    path = tmp_path / "model.pt"
    torch.save(ckpt, path)
    ByteVocab().save_vocab(str(path) + ".vocab.json")
    return path


def _greedy(loaded, prompt="hi"):
    eng = InferenceEngine(loaded.model, loaded.vocab,
                          vocab_size=loaded.vocab_size)
    cfg = SamplingConfig(temperature=0.0, max_tokens=6, rep_penalty=1.0,
                         ban_leading_punct=False)
    return eng.generate(prompt, cfg).text


def test_pt_to_dir_roundtrip(tmp_path):
    src = _ckpt(tmp_path)
    out_dir = tmp_path / "export"
    payload = convert_to_dir(str(src), str(out_dir))

    with open(out_dir / "config.json", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["format"] == "cloumi-infer/1"
    assert saved["weights"] == "model.pt"
    assert saved["signature"] == payload["signature"]
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "model.pt").is_file()

    # 目录加载与 .pt 加载结果一致
    a = _greedy(load_model(str(src)))
    b = _greedy(load_model(str(out_dir)))
    assert a == b

    # 目录 -> .pt，仍能按 train.py 方式加载
    back = tmp_path / "back.pt"
    convert_to_pt(str(out_dir), str(back))
    assert torch.load(back, weights_only=False)["state_dict"].keys()
    assert _greedy(load_model(str(back))) == a


def test_missing_vocab_falls_back_to_bytes(tmp_path):
    src = _ckpt(tmp_path)
    (tmp_path / "model.pt.vocab.json").unlink()
    out_dir = tmp_path / "no_vocab"
    convert_to_dir(str(src), str(out_dir))
    with open(out_dir / "tokenizer.json", encoding="utf-8") as f:
        assert json.load(f)["type"] == "byte"
