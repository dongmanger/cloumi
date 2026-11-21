"""GGUF 权重读取：单文件解析 + 反量化（Llama.cpp 格式 v2/v3）。

支持的类型：F32 / F16 / BF16 / F64 / I8 / I16 / I32 / Q8_0 / Q4_0 / Q4_K。
其余量化类型（Q5_x / Q6_K / Q2_K / Q3_K 等）显式报 NotImplementedError，
避免悄悄返回错误数值。

张量名沿用 llama.cpp 命名（token_embd / blk.N.attn_q ...），这里映射到
CloumiInfer 的内部命名，与 hf_loader 共用 LlamaLM 结构。
"""

from __future__ import annotations

import struct
from typing import Optional

import numpy as np
import torch

from .llama import LlamaConfig, LlamaLM
from .tokenizer import ByteVocab, HFBPEVocab

GGUF_MAGIC = b"GGUF"

# type_id -> (名称, 每 block 元素数, 每 block 字节数)
_GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}

# 标量类型的 struct 格式（array 递归时复用）
_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

# 真正实现了反量化的类型；其余类型名虽已知，但必须显式报错
_SUPPORTED = {"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64",
              "Q4_0", "Q8_0", "Q4_K"}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_value(f, vtype: int):
    if vtype == 8:                                    # string
        return _read_str(f)
    if vtype == 9:                                    # array
        etype = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_value(f, etype) for _ in range(count)]
    fmt = _SCALAR_FMT.get(vtype)
    if fmt is None:
        raise NotImplementedError(f"GGUF 元数据类型 {vtype} 不支持")
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(size))[0]


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """bfloat16 是 float32 的高 16 位，左移 16 位即可还原（numpy 无 bf16）。"""
    u16 = np.ascontiguousarray(raw).view("<u2").astype(np.uint32)
    return (u16 << 16).view(np.float32)


def dequantize(raw: np.ndarray, ttype: int, n_elements: int) -> np.ndarray:
    """把一块原始字节反量化为 float32 一维数组。"""
    info = _GGML_TYPES.get(ttype)
    if info is None:
        raise NotImplementedError(f"GGUF 量化类型 {ttype} 暂不支持")
    name, block_elems, block_bytes = info
    if name not in _SUPPORTED:
        raise NotImplementedError(f"GGUF 量化类型 {name} 暂不支持")
    raw = np.ascontiguousarray(raw)
    if n_elements % block_elems != 0:
        raise ValueError(f"{name} 张量元素数 {n_elements} 不是 block({block_elems}) 的整数倍")

    if name == "F32":
        return raw.view("<f4").astype(np.float32)
    if name == "F16":
        return raw.view("<f2").astype(np.float32)
    if name == "BF16":
        return _bf16_to_f32(raw)
    if name == "F64":
        return raw.view("<f8").astype(np.float32)
    if name == "I8":
        return raw.view(np.int8).astype(np.float32)
    if name == "I16":
        return raw.view("<i2").astype(np.float32)
    if name == "I32":
        return raw.view("<i4").astype(np.float32)
    if name == "I64":
        return raw.view("<i8").astype(np.float32)

    n = n_elements // block_elems
    b = raw.reshape(n, block_bytes)

    if name == "Q4_0":
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32).reshape(-1, 1)
        qs = b[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (np.concatenate([lo, hi], axis=1) * d).reshape(-1)

    if name == "Q8_0":
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32).reshape(-1, 1)
        qs = np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32)
        return (qs * d).reshape(-1)

    if name == "Q4_K":
        d = np.ascontiguousarray(b[:, 0:2]).view("<f2").astype(np.float32).reshape(-1)
        dmin = np.ascontiguousarray(b[:, 2:4]).view("<f2").astype(np.float32).reshape(-1)
        scales = b[:, 4:16].astype(np.int32)
        qs = b[:, 16:]
        sc = np.empty((n, 8), np.float32)
        mn = np.empty((n, 8), np.float32)
        for j in range(4):
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
            mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
        out = np.empty((n, 256), np.float32)
        for c in range(4):
            sub = qs[:, c * 32:(c + 1) * 32]
            d1 = (d * sc[:, 2 * c]).reshape(-1, 1)
            m1 = (dmin * mn[:, 2 * c]).reshape(-1, 1)
            d2 = (d * sc[:, 2 * c + 1]).reshape(-1, 1)
            m2 = (dmin * mn[:, 2 * c + 1]).reshape(-1, 1)
            out[:, c * 64:c * 64 + 32] = (sub & 0x0F).astype(np.float32) * d1 - m1
            out[:, c * 64 + 32:c * 64 + 64] = (sub >> 4).astype(np.float32) * d2 - m2
        return out.reshape(-1)

    raise NotImplementedError(f"GGUF 量化类型 {name} 暂不支持")


class GGUFReader:
    """GGUF 文件读取器：解析 header / metadata / tensor_info，按需反量化。"""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"不是 GGUF 文件（magic 不匹配）: {path}")
            self.version = struct.unpack("<I", f.read(4))[0]
            if self.version not in (2, 3):
                raise NotImplementedError(f"仅支持 GGUF v2/v3，收到 v{self.version}")
            self.tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]

            self.metadata = {}
            for _ in range(kv_count):
                key = _read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                self.metadata[key] = _read_value(f, vtype)

            self.tensors = {}
            for _ in range(self.tensor_count):
                name = _read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
                ttype = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]
                n_elements = int(np.prod(dims)) if dims else 1
                info = _GGML_TYPES.get(ttype)
                if info is None:
                    raise NotImplementedError(f"张量 {name} 的类型 {ttype} 暂不支持")
                _, block_elems, block_bytes = info
                if info[0] not in _SUPPORTED:
                    raise NotImplementedError(
                        f"张量 {name} 的量化类型 {info[0]} 暂不支持")
                nbytes = (n_elements // block_elems) * block_bytes
                self.tensors[name] = {
                    "shape": tuple(reversed(dims)),   # GGUF dims 是反序（最内层在前）
                    "type": ttype,
                    "offset": offset,
                    "n_elements": n_elements,
                    "nbytes": nbytes,
                }
            align = int(self.metadata.get("general.alignment", 32))
            pos = f.tell()
            self.data_start = pos + (-pos) % align

        self._mm = np.memmap(path, dtype=np.uint8, mode="r")

    def close(self):
        mm = getattr(self, "_mm", None)
        if mm is not None:
            self._mm = None
            del mm

    def tensor(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        start = self.data_start + info["offset"]
        raw = np.asarray(self._mm[start:start + info["nbytes"]])
        flat = dequantize(raw, info["type"], info["n_elements"])
        return flat.reshape(info["shape"])

    def torch_tensor(self, name: str, dtype=torch.float32) -> torch.Tensor:
        return torch.from_numpy(self.tensor(name)).to(dtype).clone()


# llama.cpp 张量名 -> 内部名
_GGUF_TOP = {
    "token_embd.weight": "tok_emb.weight",
    "output_norm.weight": "ln_final.weight",
    "output.weight": "out_head.weight",
}
_GGUF_LAYER = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_output": "attn.o_proj",
    "attn_norm": "ln1",
    "ffn_norm": "ln2",
    "ffn_gate": "mlp.gate",
    "ffn_up": "mlp.up",
    "ffn_down": "mlp.down",
}


def gguf_key_to_internal(key: str) -> Optional[str]:
    if key in _GGUF_TOP:
        return _GGUF_TOP[key]
    if key.startswith("blk."):
        parts = key.split(".")
        if len(parts) >= 3:
            try:
                idx = int(parts[1])
            except ValueError:
                return None
            rest = ".".join(parts[2:])              # e.g. attn_q.weight
            for prefix, mine in _GGUF_LAYER.items():
                if rest.startswith(prefix + "."):
                    return f"layers.{idx}.{mine}{rest[len(prefix):]}"
    return None


def _gguf_config(reader: GGUFReader) -> LlamaConfig:
    meta = reader.metadata
    arch = meta.get("general.architecture", "llama")
    prefix = f"{arch}."
    emb = reader.tensors.get("token_embd.weight")
    if emb is None:
        raise ValueError("GGUF 缺少 token_embd.weight，无法确定词表规模")
    vocab_size, hidden = emb["shape"]
    n_layers = int(meta.get(prefix + "block_count", 0))
    n_heads = int(meta.get(prefix + "attention.head_count", 0))
    if n_layers <= 0 or n_heads <= 0:
        raise ValueError("GGUF 元数据缺少 block_count / attention.head_count")
    n_kv = int(meta.get(prefix + "attention.head_count_kv", n_heads) or n_heads)
    head_dim = meta.get(prefix + "attention.key_length")
    rope_scaling = None
    sc_type = meta.get(prefix + "rope.scaling.type")
    if sc_type and sc_type != "none":
        if sc_type != "linear":
            raise NotImplementedError(f"GGUF rope.scaling={sc_type} 暂不支持（仅 linear）")
        rope_scaling = {"rope_type": "linear",
                        "factor": float(meta.get(prefix + "rope.scaling.factor", 1.0))}
    return LlamaConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(hidden),
        num_layers=n_layers,
        num_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=int(head_dim) if head_dim else None,
        intermediate_size=int(meta.get(prefix + "feed_forward_length", 0)) or None,
        max_position=int(meta.get(prefix + "context_length", 4096)),
        rms_norm_eps=float(meta.get(prefix + "attention.layer_norm_rms_epsilon", 1e-5)),
        rope_theta=float(meta.get(prefix + "rope.freq_base", 10000.0)),
        rope_scaling=rope_scaling,
        tie_word_embeddings="output.weight" not in reader.tensors,
    )


def _gguf_vocab(reader: GGUFReader):
    tokens = reader.metadata.get("tokenizer.ggml.tokens")
    merges = reader.metadata.get("tokenizer.ggml.merges")
    if not tokens:
        print("[cloumi-infer] GGUF 未内嵌 tokenizer，回退 ByteVocab")
        return ByteVocab()
    vocab = {t: i for i, t in enumerate(tokens)}
    if not merges:
        print("[cloumi-infer] GGUF 词表缺少 merges，按单 token 编码")
        merges = []
    return HFBPEVocab(vocab, merges)


def load_gguf_model(path: str, device: str = "cpu"):
    """加载 GGUF 单文件（反量化为 float32），返回 LoadedModel。"""
    from .registry import LoadedModel

    reader = GGUFReader(path)
    try:
        cfg = _gguf_config(reader)
        state = {}
        for key in reader.tensors:
            internal = gguf_key_to_internal(key)
            if internal is None:
                continue                       # GGUF 可能带非模型张量（如 rope 表）
            state[internal] = reader.torch_tensor(key)
        model = LlamaLM(cfg)
        missing, extra = model.load_state_dict(state, strict=False)
        if cfg.tie_word_embeddings and "out_head.weight" not in state:
            missing = [m for m in missing if m != "out_head.weight"]
        if missing:
            raise RuntimeError(f"GGUF 权重缺少字段: {missing[:5]}")
        if extra:
            raise RuntimeError(f"GGUF 权重存在多余字段: {extra[:5]}")
        model = model.to(device).eval()
        vocab = _gguf_vocab(reader)
        meta = {"format": "gguf", "architecture": reader.metadata.get("general.architecture"),
                "quant_types": sorted({_GGML_TYPES[t["type"]][0]
                                       for t in reader.tensors.values()})}
        return LoadedModel(model, vocab, cfg, path, cfg.vocab_size, meta=meta)
    finally:
        reader.close()
