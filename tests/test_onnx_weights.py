"""ONNX 权重源测试：只解析 initializer，复用 LlamaLM 执行。"""

from __future__ import annotations

import json

import pytest
import torch

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from cloumi_infer.llama import LlamaConfig, LlamaLM  # noqa: E402
from cloumi_infer.onnx_weights import load_onnx_model  # noqa: E402

VOCAB, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, INTER = 32, 8, 1, 2, 1, 4, 16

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
}

_HF_NAMES = {
    "tok_emb.weight": "model.embed_tokens.weight",
    "ln_final.weight": "model.norm.weight",
    "out_head.weight": "lm_head.weight",
    "layers.0.ln1.weight": "model.layers.0.input_layernorm.weight",
    "layers.0.ln2.weight": "model.layers.0.post_attention_layernorm.weight",
    "layers.0.attn.q_proj.weight": "model.layers.0.self_attn.q_proj.weight",
    "layers.0.attn.k_proj.weight": "model.layers.0.self_attn.k_proj.weight",
    "layers.0.attn.v_proj.weight": "model.layers.0.self_attn.v_proj.weight",
    "layers.0.attn.o_proj.weight": "model.layers.0.self_attn.o_proj.weight",
    "layers.0.mlp.gate.weight": "model.layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up.weight": "model.layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down.weight": "model.layers.0.mlp.down_proj.weight",
}


def _build(tmp_path, with_config: bool = True, drop_emb: bool = False):
    cfg = LlamaConfig.from_dict(_CONFIG)
    torch.manual_seed(0)
    state = LlamaLM(cfg).state_dict()

    inits = []
    for internal, hf_name in _HF_NAMES.items():
        if drop_emb and internal == "tok_emb.weight":
            continue
        inits.append(numpy_helper.from_array(state[internal].numpy(), name=hf_name))
    graph = helper.make_graph(
        [], "tiny_llama", [],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, VOCAB])])
    graph.initializer.extend(inits)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "model.onnx"
    onnx.save(proto, str(path))

    if with_config:
        (tmp_path / "config.json").write_text(json.dumps(_CONFIG), encoding="utf-8")
    return str(path), state


def test_load_onnx_model_with_config(tmp_path):
    path, state = _build(tmp_path)
    loaded = load_onnx_model(path)
    assert loaded.meta["format"] == "onnx"
    model = loaded.model
    assert model.num_layers == LAYERS
    assert model.head_dim == HEAD_DIM
    assert torch.allclose(model.tok_emb.weight, state["tok_emb.weight"])
    logits = model.forward(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)


def test_load_onnx_without_config_needs_embedding(tmp_path):
    # 无 sidecar config.json 且拿不到 tok_emb → 无法推断结构，必须报错而非瞎猜
    path, _ = _build(tmp_path, with_config=False, drop_emb=True)
    with pytest.raises(ValueError, match="config.json"):
        load_onnx_model(path)
