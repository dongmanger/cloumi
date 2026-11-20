"""CLI 冒烟测试：极小模型 + 字节词表，跑通 generate / 批量 / bench。"""

import json

import torch

from cloumi_infer import cli
from cloumi_infer.helix import HelixLM
from cloumi_infer.tokenizer import ByteVocab


def _make_ckpt(tmp_path):
    torch.manual_seed(0)
    m = HelixLM(vocab_size=260, embed=32, num_layers=2, max_seq=16,
                dropout=0.0, d_state=8, window=8, n_heads=2)
    ckpt = {
        "state_dict": m.state_dict(),
        "vocab_size": 260, "embed": 32, "layers": 2, "max_seq": 16,
        "d_state": 8, "window": 8, "n_heads": 2,
    }
    path = tmp_path / "model.pt"
    torch.save(ckpt, path)
    ByteVocab().save_vocab(str(path) + ".vocab.json")
    return path


def test_generate_single(tmp_path, capsys):
    path = _make_ckpt(tmp_path)
    rc = cli.main(["generate", "--ckpt", str(path), "--prompt", "hi",
                   "--max-tokens", "4", "--temperature", "0", "--stats"])
    assert rc == 0
    out = capsys.readouterr()
    assert "tok/s" in out.err


def test_generate_seed_reproducible(tmp_path):
    path = _make_ckpt(tmp_path)
    args = ["generate", "--ckpt", str(path), "--prompt", "hello",
            "--max-tokens", "6", "--temperature", "1.0", "--seed", "7"]
    assert cli.main(args) == 0

    # 直接比较两次引擎输出
    from cloumi_infer.engine import InferenceEngine
    from cloumi_infer.registry import load_model
    from cloumi_infer.sampling import SamplingConfig

    loaded = load_model(str(path))
    eng = InferenceEngine(loaded.model, loaded.vocab,
                          vocab_size=loaded.vocab_size)
    cfg = SamplingConfig(temperature=1.0, max_tokens=6, seed=7,
                         rep_penalty=1.0, ban_leading_punct=False)
    assert eng.generate("hello", cfg).text == eng.generate("hello", cfg).text


def test_generate_batch(tmp_path):
    path = _make_ckpt(tmp_path)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("你好\n世界\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    rc = cli.main(["generate", "--ckpt", str(path), "--input", str(prompts),
                   "--output", str(out), "--max-tokens", "3", "--temperature", "0"])
    assert rc == 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["prompt"] == "你好"
    assert "tokens_per_s" in rec


def test_bench(tmp_path, capsys):
    path = _make_ckpt(tmp_path)
    rc = cli.main(["bench", "--ckpt", str(path), "--max-tokens", "4",
                   "--repeats", "1"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "avg_tokens_per_s" in data and len(data["runs"]) == 1
