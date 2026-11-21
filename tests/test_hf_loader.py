"""HF 权重目录测试：权重名映射、tokenizer.json 词表、safetensors / .bin 加载。"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cloumi_infer.hf_loader import hf_key_to_internal, load_hf_model, map_hf_state_dict
from cloumi_infer.llama import LlamaConfig, LlamaLM
from cloumi_infer.registry import load_model
from cloumi_infer.tokenizer import HFBPEVocab

safetensors = pytest.importorskip("safetensors.torch")

VOCAB, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, INTER = 32, 8, 2, 2, 1, 4, 16

_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "vocab_size": VOCAB,
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "head_dim": HEAD_DIM,
    "intermediate_size": INTER,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
}

_BPE_VOCAB = {ch: i + 5 for i, ch in enumerate("helo w")}
_BPE_VOCAB["lo"] = 11

_TOKENIZER = {
    "model": {"type": "BPE", "vocab": _BPE_VOCAB, "merges": [["l", "o"]]}
}

_LAYER_FIELDS = {
    "ln1.weight": "input_layernorm.weight",
    "ln2.weight": "post_attention_layernorm.weight",
    "attn.q_proj.weight": "self_attn.q_proj.weight",
    "attn.k_proj.weight": "self_attn.k_proj.weight",
    "attn.v_proj.weight": "self_attn.v_proj.weight",
    "attn.o_proj.weight": "self_attn.o_proj.weight",
    "mlp.gate.weight": "mlp.gate_proj.weight",
    "mlp.up.weight": "mlp.up_proj.weight",
    "mlp.down.weight": "mlp.down_proj.weight",
}


def _ref_state(cfg: LlamaConfig | None = None):
    cfg = cfg or LlamaConfig.from_dict(_CONFIG)
    torch.manual_seed(0)
    return cfg, LlamaLM(cfg).state_dict()


def _to_hf(state: dict) -> dict:
    """内部命名 -> HF 命名（测试用的反向映射）。"""
    out = {}
    for key, val in state.items():
        if key == "tok_emb.weight":
            out["model.embed_tokens.weight"] = val
        elif key == "ln_final.weight":
            out["model.norm.weight"] = val
        elif key == "out_head.weight":
            out["lm_head.weight"] = val.clone()      # 解绑共享存储，safetensors 不接受共享
        elif key.startswith("layers."):
            parts = key.split(".", 2)
            idx, rest = parts[1], parts[2]
            out[f"model.layers.{idx}.{_LAYER_FIELDS[rest]}"] = val
        else:
            raise KeyError(key)
    return out


def _make_dir(tmp_path, state: dict, cfg: LlamaConfig, safetensors_fmt: bool = True,
              with_lm_head: bool = True, tie: bool = False):
    raw = dict(_CONFIG)
    raw.update({"tie_word_embeddings": tie})
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(_TOKENIZER), encoding="utf-8")
    hf_state = _to_hf(state)
    if not with_lm_head:
        hf_state.pop("lm_head.weight")
    if safetensors_fmt:
        safetensors.save_file(hf_state, str(tmp_path / "model.safetensors"))
    else:
        torch.save(hf_state, str(tmp_path / "pytorch_model.bin"))
    return str(tmp_path)


# ---------------------------------------------------------------- 名称映射

def test_hf_key_to_internal():
    assert hf_key_to_internal("model.embed_tokens.weight") == ("tok_emb.weight", False)
    assert hf_key_to_internal("model.norm.weight") == ("ln_final.weight", False)
    assert hf_key_to_internal("lm_head.weight") == ("out_head.weight", False)
    assert hf_key_to_internal("model.layers.7.self_attn.q_proj.weight") == (
        "layers.7.attn.q_proj.weight", False)
    assert hf_key_to_internal("model.layers.0.mlp.down_proj.weight") == (
        "layers.0.mlp.down.weight", False)
    new, skip = hf_key_to_internal("model.layers.0.self_attn.rotary_emb.inv_freq")
    assert skip is True
    assert hf_key_to_internal("some.unknown.weight") == ("some.unknown.weight", False)


def test_map_state_dict_reports_unexpected():
    state = {"model.embed_tokens.weight": torch.zeros(2, 2),
             "vit.patch_embed.weight": torch.zeros(1)}
    mapped, skipped, unexpected = map_hf_state_dict(state)
    assert list(mapped) == ["tok_emb.weight"]
    assert unexpected == ["vit.patch_embed.weight"]
    assert skipped == []


# ---------------------------------------------------------------- 词表

def test_hfpe_vocab_from_tokenizer_json(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_TOKENIZER), encoding="utf-8")
    vocab = HFBPEVocab.from_tokenizer_json(str(path))
    assert vocab.size() == 12
    ids = vocab.encode("hello")
    assert all(isinstance(i, int) and i >= 5 for i in ids)
    assert vocab.decode(ids) == "hello"
    # 空格在 byte-level BPE 里是 "Ġ"，未进词表时应回退 UNK 而不是崩溃
    assert vocab.encode("hello w")[:4] == ids[:4]


def test_hfpe_vocab_rejects_non_bpe(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"type": "Unigram", "vocab": {}}}),
                    encoding="utf-8")
    with pytest.raises(NotImplementedError):
        HFBPEVocab.from_tokenizer_json(str(path))


# ---------------------------------------------------------------- 加载

def test_load_hf_model_safetensors(tmp_path):
    cfg, state = _ref_state()
    path = _make_dir(tmp_path, state, cfg)

    loaded = load_hf_model(path)
    assert loaded.meta["format"] == "hf"
    assert loaded.meta["architectures"] == ["LlamaForCausalLM"]
    assert isinstance(loaded.vocab, HFBPEVocab)
    model = loaded.model
    assert not model.out_head.weight is model.tok_emb.weight
    assert torch.allclose(model.tok_emb.weight, state["tok_emb.weight"])
    assert torch.allclose(model.layers[1].mlp.down.weight,
                          state["layers.1.mlp.down.weight"])
    logits = model.forward(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)


def test_load_hf_model_bin_fallback(tmp_path):
    cfg, state = _ref_state()
    path = _make_dir(tmp_path, state, cfg, safetensors_fmt=False)
    loaded = load_hf_model(path)
    assert torch.allclose(loaded.model.layers[0].attn.q_proj.weight,
                          state["layers.0.attn.q_proj.weight"])


def test_load_hf_tied_without_lm_head(tmp_path):
    cfg = LlamaConfig.from_dict({**_CONFIG, "tie_word_embeddings": True})
    _, state = _ref_state(cfg)
    path = _make_dir(tmp_path, state, cfg, with_lm_head=False, tie=True)
    loaded = load_hf_model(path)
    model = loaded.model
    assert model.out_head.weight is model.tok_emb.weight
    assert torch.allclose(model.out_head.weight, state["tok_emb.weight"])


def test_load_hf_model_rejects_unmapped(tmp_path):
    cfg, state = _ref_state()
    path = _make_dir(tmp_path, state, cfg)
    hf_state = _to_hf(state)
    hf_state["vision.tower.weight"] = torch.zeros(2, 2)
    safetensors.save_file(hf_state, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="无法映射"):
        load_hf_model(path)


def test_registry_autodetect_hf_dir(tmp_path):
    cfg, state = _ref_state()
    path = _make_dir(tmp_path, state, cfg)
    loaded = load_model(path)
    assert loaded.meta["format"] == "hf"
    assert isinstance(loaded.model, LlamaLM)


def test_load_hf_model_respects_dtype(tmp_path):
    cfg, state = _ref_state()
    path = _make_dir(tmp_path, state, cfg)
    loaded = load_hf_model(path, dtype="float16")
    assert loaded.model.tok_emb.weight.dtype == torch.float16
