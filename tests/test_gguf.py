"""GGUF 读取与反量化测试：合成最小 v3 文件（纯 numpy，无外部依赖）。"""

from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from cloumi_infer.gguf import GGUFReader, dequantize, load_gguf_model

# 类型 id
F32, Q8_0, Q4_0, Q4_K, Q5_0 = 0, 8, 2, 12, 6

VOCAB, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, INTER = 32, 8, 1, 2, 1, 4, 16

# 元数据值类型
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)


# ---------------------------------------------------------------- 构造 GGUF

def _w_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _w_val(vtype: int, value) -> bytes:
    if vtype == _STR:
        return _w_str(value)
    if vtype == _ARR:
        etype, items = value
        out = struct.pack("<I", etype) + struct.pack("<Q", len(items))
        for item in items:
            out += _w_val(etype, item)
        return out
    fmt = {_U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I",
           _I32: "<i", _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q",
           _F64: "<d"}[vtype]
    return struct.pack(fmt, value)


def _f32(arr) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def _q8_0(arr: np.ndarray) -> bytes:
    """按 llama.cpp 规则把 float32 一维数组量化成 Q8_0（d=max/127 的近似）。"""
    flat = arr.reshape(-1).astype(np.float32)
    out = bytearray()
    for start in range(0, flat.size, 32):
        blk = flat[start:start + 32]
        d = np.float32(np.abs(blk).max() / 127.0) or np.float32(1.0)
        qs = np.clip(np.round(blk / d), -127, 127).astype(np.int8)
        out += struct.pack("<e", float(d))
        out += qs.tobytes()
    return bytes(out)


def _write_gguf(path, tensors, metadata=None) -> None:
    """tensors: [(name, dims_gguf_order, ttype, raw_bytes)]"""
    metadata = metadata or {}
    align = 32
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(metadata))
    for key, (vtype, value) in metadata.items():
        header += _w_str(key) + struct.pack("<I", vtype) + _w_val(vtype, value)

    offset = 0
    infos = b""
    blobs = []
    for name, dims, ttype, raw in tensors:
        infos += _w_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", ttype) + struct.pack("<Q", offset)
        offset += len(raw)
        offset += (-offset) % align
        blobs.append(raw + b"\x00" * ((-len(raw)) % align))

    body = header + infos
    body += b"\x00" * ((-len(body)) % align)
    with open(path, "wb") as f:
        f.write(body + b"".join(blobs))


def _tiny_tensors(state: dict, quant: bool = False):
    """内部名 state_dict -> GGUF 张量列表（dims 反序）。"""
    table = [
        ("token_embd.weight", "tok_emb.weight"),
        ("output_norm.weight", "ln_final.weight"),
    ]
    layer = [
        ("attn_norm.weight", "ln1.weight"),
        ("attn_q.weight", "attn.q_proj.weight"),
        ("attn_k.weight", "attn.k_proj.weight"),
        ("attn_v.weight", "attn.v_proj.weight"),
        ("attn_output.weight", "attn.o_proj.weight"),
        ("ffn_norm.weight", "ln2.weight"),
        ("ffn_gate.weight", "mlp.gate.weight"),
        ("ffn_up.weight", "mlp.up.weight"),
        ("ffn_down.weight", "mlp.down.weight"),
    ]
    out = []
    for gguf_name, internal in table:
        arr = state[internal].numpy()
        out.append((gguf_name, tuple(reversed(arr.shape)), F32, _f32(arr)))
    for gguf_name, internal in layer:
        arr = state[f"layers.0.{internal}"].numpy()
        if quant and gguf_name == "attn_q.weight":
            out.append((f"blk.0.{gguf_name}", tuple(reversed(arr.shape)),
                        Q8_0, _q8_0(arr)))
        else:
            out.append((f"blk.0.{gguf_name}", tuple(reversed(arr.shape)), F32, _f32(arr)))
    return out


def _meta():
    return {
        "general.architecture": (_STR, "llama"),
        "general.alignment": (_U32, 32),
        "llama.block_count": (_U32, LAYERS),
        "llama.attention.head_count": (_U32, HEADS),
        "llama.attention.head_count_kv": (_U32, KV_HEADS),
        "llama.attention.key_length": (_U32, HEAD_DIM),
        "llama.feed_forward_length": (_U32, INTER),
        "llama.context_length": (_U32, 64),
        "llama.rope.freq_base": (_F32, 10000.0),
        "llama.attention.layer_norm_rms_epsilon": (_F32, 1e-5),
        "tokenizer.ggml.tokens": (_ARR, (_STR, [f"t{i}" for i in range(VOCAB)])),
    }


def _ref_state():
    from cloumi_infer.llama import LlamaConfig, LlamaLM

    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=HIDDEN, num_layers=LAYERS,
                      num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                      intermediate_size=INTER, max_position=64)
    torch.manual_seed(0)
    return cfg, LlamaLM(cfg).state_dict()


# ---------------------------------------------------------------- 反量化

def test_dequantize_q4_0():
    d = struct.pack("<e", 0.5)
    raw = d + bytes(range(16))
    out = dequantize(np.frombuffer(raw, np.uint8), Q4_0, 32)
    assert out.shape == (32,)
    # 低 nibble 为前 16 个元素，高 nibble 为后 16 个（都要乘 d=0.5）
    assert np.allclose(out[:16], (np.arange(16) - 8.0) * 0.5)
    assert np.allclose(out[16:], -8 * 0.5)


def test_dequantize_q8_0():
    d = struct.pack("<e", 0.25)
    qs = struct.pack("<4b", -128, 0, 1, 127) + b"\x00" * 28
    out = dequantize(np.frombuffer(d + qs, np.uint8), Q8_0, 32)
    assert out.shape == (32,)
    assert np.allclose(out[:4], [-32.0, 0.0, 0.25, 31.75])


def test_dequantize_q4_k():
    raw = struct.pack("<e", 1.0) + struct.pack("<e", 0.0)
    raw += bytes([1] * 12)          # 8 个 scale=1、8 个 min=0（按 Q4_K 位打包规则）
    raw += bytes([0x21] * 128)      # 每字节低 nibble=1、高 nibble=2
    out = dequantize(np.frombuffer(raw, np.uint8), Q4_K, 256)
    assert out.shape == (256,)
    for c in range(4):
        assert np.allclose(out[c * 64:c * 64 + 32], 1.0)
        assert np.allclose(out[c * 64 + 32:c * 64 + 64], 2.0)


def test_dequantize_unsupported_type():
    with pytest.raises(NotImplementedError):
        dequantize(np.zeros(32, np.uint8), Q5_0, 32)
    with pytest.raises(ValueError):
        dequantize(np.zeros(18, np.uint8), Q4_0, 33)   # 非 block 整数倍


# ---------------------------------------------------------------- 文件解析

def test_reader_and_load_model(tmp_path):
    cfg, state = _ref_state()
    path = tmp_path / "tiny.gguf"
    _write_gguf(str(path), _tiny_tensors(state), _meta())

    reader = GGUFReader(str(path))
    try:
        assert reader.version == 3
        assert reader.metadata["general.architecture"] == "llama"
        assert reader.tensors["token_embd.weight"]["shape"] == (VOCAB, HIDDEN)
        assert reader.tensors["blk.0.attn_q.weight"]["shape"] == (HIDDEN, HIDDEN)
        emb = reader.tensor("token_embd.weight")
        assert emb.shape == (VOCAB, HIDDEN)
        assert np.allclose(emb, state["tok_emb.weight"].numpy())
    finally:
        reader.close()

    loaded = load_gguf_model(str(path))
    assert loaded.meta["format"] == "gguf"
    assert loaded.vocab.size() == VOCAB
    model = loaded.model
    assert model.out_head.weight is model.tok_emb.weight      # 无 output.weight → tied
    assert torch.allclose(model.tok_emb.weight, state["tok_emb.weight"])
    logits = model.forward(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)


def test_quantized_tensor_matches_dequantize(tmp_path):
    cfg, state = _ref_state()
    path = tmp_path / "tiny_q8.gguf"
    _write_gguf(str(path), _tiny_tensors(state, quant=True), _meta())

    loaded = load_gguf_model(str(path))
    got = loaded.model.layers[0].attn.q_proj.weight.detach().numpy()
    ref = state["layers.0.attn.q_proj.weight"].numpy()
    assert got.shape == ref.shape
    # Q8_0 有损，但误差应远小于权重幅度
    assert np.abs(got - ref).max() < 0.05


def test_reader_rejects_bad_magic_and_version(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 20)
    with pytest.raises(ValueError):
        GGUFReader(str(bad))

    old = tmp_path / "old.gguf"
    old.write_bytes(b"GGUF" + struct.pack("<I", 1) + b"\x00" * 16)
    with pytest.raises(NotImplementedError):
        GGUFReader(str(old))


def test_reader_rejects_unsupported_quant(tmp_path):
    cfg, state = _ref_state()
    tensors = _tiny_tensors(state)
    # 把 q_proj 标成 Q5_K（类型 13，未实现）
    tensors = [(n, d, 13, raw) if n == "blk.0.attn_q.weight" else (n, d, t, raw)
               for n, d, t, raw in tensors]
    path = tmp_path / "q5k.gguf"
    _write_gguf(str(path), tensors, _meta())
    with pytest.raises(NotImplementedError):
        GGUFReader(str(path))


def test_gguf_key_mapping():
    from cloumi_infer.gguf import gguf_key_to_internal

    assert gguf_key_to_internal("token_embd.weight") == "tok_emb.weight"
    assert gguf_key_to_internal("output.weight") == "out_head.weight"
    assert (gguf_key_to_internal("blk.3.attn_q.weight")
            == "layers.3.attn.q_proj.weight")
    assert gguf_key_to_internal("blk.0.ffn_down.weight") == "layers.0.mlp.down.weight"
    assert gguf_key_to_internal("blk.0.attn_q.bias") == "layers.0.attn.q_proj.bias"
    assert gguf_key_to_internal("rope_freqs.weight") is None
