"""导出 Helix 模型为 ESP32/R329 可用的 C 头文件（INT8 / INT4 量化）。

量化策略（与 Cloumi-Text-Helix 固件一致）：
  - Linear / Embedding 权重 -> INT8（per-tensor 对称）或 INT4（per-channel）
  - LayerNorm weight/bias   -> int16（scale 1/256）
  - bias                    -> int32（scale 1/1024）
  - SSM 的 A_log / D        -> float（参数极小，不量化）

与 Nucleus/export_helix.py 的差异：
  - 输入支持 .pt 与自描述目录；
  - 结构超参优先取 config，维度以 state_dict 为准并交叉校验；
  - 头部写入 HELIX_MODEL_SIGNATURE / HELIX_KERNEL_VERSION，供部署端核对。
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch

from .backend_c import kernel_info
from .config import ModelConfig
from .c_serialize import array_to_c_string
from .quantize import quantize_int4, quantize_tensor


# ---------------------------------------------------------------- 读取

def _read_source(src: str, vocab_path: Optional[str] = None):
    """返回 (state_dict, ModelConfig, 词表路径)。"""
    if os.path.isdir(src):
        cfg_file = os.path.join(src, "config.json")
        if not os.path.isfile(cfg_file):
            raise FileNotFoundError(f"目录缺少 config.json: {src}")
        with open(cfg_file, encoding="utf-8") as f:
            raw = json.load(f)
        cfg = ModelConfig.from_dict(raw.get("model", raw))
        weights = os.path.join(src, raw.get("weights", "model.pt"))
        if weights.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(weights)
        else:
            obj = torch.load(weights, map_location="cpu", weights_only=False)
            sd = obj.get("state_dict", obj)
        vocab = vocab_path or raw.get("tokenizer")
        if vocab and not os.path.isabs(vocab):
            vocab = os.path.join(src, vocab)
        return sd, cfg, vocab

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if "state_dict" not in ckpt:
        raise ValueError(f"不是有效的 checkpoint（缺 state_dict）: {src}")
    cfg = ModelConfig.from_dict(ckpt)
    side = os.path.join(os.path.dirname(src), "config.json")
    if os.path.isfile(side):
        with open(side, encoding="utf-8") as f:
            meta = json.load(f)
        cfg = ModelConfig.from_dict({**ckpt, **meta.get("model", meta)})
    vocab = vocab_path or (src + ".vocab.json")
    if not os.path.isfile(vocab):
        vocab = None
    return ckpt["state_dict"], cfg, vocab


# ---------------------------------------------------------------- C 字面量

def _c_float(v, fmt="%.9g") -> str:
    """合法 C 浮点字面量（必须带小数点或指数，避免 `1f`）。"""
    s = fmt % float(v)
    if "." not in s and "e" not in s and "E" not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s + "f"


def _float_array_2d(name, data, fmt="%.9g") -> str:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    lines = [f"static const float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{"]
    for r in range(arr.shape[0]):
        row = ", ".join(_c_float(v, fmt) for v in arr[r])
        lines.append("  {" + row + "},")
    lines.append("};")
    return "\n".join(lines)


def emit_vocab_table(vocab_path: str, V: int, lines: list) -> None:
    """idx2char 词表 -> UTF-8 字节表 + 偏移表。"""
    with open(vocab_path, encoding="utf-8") as f:
        idx2char = json.load(f)["idx2char"]

    byte_buf = bytearray()
    offsets = [0]
    for i in range(V):
        byte_buf.extend(idx2char.get(str(i), "?").encode("utf-8"))
        offsets.append(len(byte_buf))

    lines.append("// 词表（UTF-8 字节 + 偏移，用于解码输出文本）")
    lines.append(f"static const uint8_t helix_vocab_bytes[{len(byte_buf)}] PROGMEM = {{")
    line = "  "
    for b in byte_buf:
        tok = f"{b},"
        if len(line) + len(tok) > 90:
            lines.append(line)
            line = "  " + tok
        else:
            line += tok
    if line.strip():
        lines.append(line)
    lines.append("};")

    lines.append(f"static const uint16_t helix_vocab_off[{V + 1}] PROGMEM = {{")
    line = "  "
    for o in offsets:
        tok = f"{o},"
        if len(line) + len(tok) > 90:
            lines.append(line)
            line = "  " + tok
        else:
            line += tok
    if line.strip():
        lines.append(line)
    lines.append("};")
    lines.append("")


def emit_rope_table(meta: dict, lines: list) -> None:
    """RoPE cos/sin 表，公式与 helix.py 一致（保证与 PyTorch 逐位对齐）。"""
    theta = meta["rope_theta"]
    inv_freq = 1.0 / (theta ** (np.arange(0, meta["head_dim"], 2, dtype=np.float32)
                                / float(meta["head_dim"])))
    freqs = np.outer(np.arange(meta["rope_max"], dtype=np.float32), inv_freq)
    lines.append("// RoPE 旋转位置编码表（float32，[HELIX_ROPE_MAX][HELIX_HEAD_DIM/2]）")
    lines.append(_float_array_2d("helix_rope_cos", np.cos(freqs).astype(np.float32)))
    lines.append("")
    lines.append(_float_array_2d("helix_rope_sin", np.sin(freqs).astype(np.float32)))
    lines.append("")


# ---------------------------------------------------------------- 量化

def quantize_state_dict(sd: dict, bits: int = 8,
                        fp16_head: bool = False) -> tuple:
    """返回 (q_weights, scales)。q_weights 已是可写 C 的 numpy 数组。"""
    q, scales = {}, {}
    for k, v in sd.items():
        v = v.cpu().numpy()

        # 混合精度：输出头保留浮点动态范围，消除 int8 离群值导致的复读
        if fp16_head and k in ("tok_emb.weight", "out_head.weight"):
            q[k] = v.astype(np.float16).view(np.uint16)
            continue

        if k.endswith("ssm.A_log") or k.endswith("ssm.D"):
            q[k] = v.astype(np.float32)
            continue

        if ("ln" in k or k.startswith("ln_final.")) and (k.endswith(".weight") or k.endswith(".bias")):
            q[k] = np.clip(np.round(v * 256), -32768, 32767).astype(np.int16)
            continue

        if k.endswith(".bias"):
            q[k] = np.clip(np.round(v * 1024), -2147483648, 2147483647).astype(np.int32)
            continue

        if bits == 4:
            qi, scale = quantize_int4(v)        # per-channel
            q[k] = qi
            scales[k] = scale
        else:
            qi, scale = quantize_tensor(v)      # per-tensor
            q[k] = qi.astype(np.int8)
            scales[k] = float(scale)
    return q, scales


# ---------------------------------------------------------------- 结构

def _dim(sd: dict, key: str, idx: int) -> int:
    return int(sd[key].shape[idx])


def detect_structure(sd: dict) -> dict:
    """从 state_dict 推断 Q/KV 拆分方式。"""
    l0 = "layers.0."
    d_inner = _dim(sd, l0 + "in_proj.weight", 0) // 2

    if l0 + "q_proj.weight" in sd:
        q_mode, q_rank = "proj", 0
    elif l0 + "q_down.weight" in sd:
        if _dim(sd, l0 + "q_up.weight", 0) == 3 * d_inner:
            raise NotImplementedError(
                "检测到旧版 QKV 联合低秩结构（q_up 输出 = 3*d_inner），已废弃，"
                "请用新版结构重新训练。")
        q_mode, q_rank = "lowrank", _dim(sd, l0 + "q_down.weight", 0)
    else:
        raise NotImplementedError("无法识别 Q 投影结构（缺少 q_proj / q_down）")

    if l0 + "kv_down.weight" in sd:
        raise NotImplementedError("MLA（kv_down/k_up/v_up）推理端尚未落地，暂不支持导出。")
    if l0 + "kv_proj.weight" not in sd:
        raise NotImplementedError("无法识别 K/V 投影结构（缺少 kv_proj）")
    return {"q_mode": q_mode, "q_rank": q_rank}


def build_meta(sd: dict, cfg: ModelConfig) -> dict:
    """合并 config 与权重形状，冲突以权重为准，返回导出用元数据。"""
    vocab = _dim(sd, "tok_emb.weight", 0)
    embed = _dim(sd, "tok_emb.weight", 1)
    n_weight_blocks = 0
    while f"layers.{n_weight_blocks}.in_proj.weight" in sd:
        n_weight_blocks += 1
    if not n_weight_blocks:
        raise ValueError("state_dict 缺少 layers.0.in_proj.weight")

    d_inner = _dim(sd, "layers.0.in_proj.weight", 0) // 2
    d_state = (_dim(sd, "layers.0.ssm.x_proj.weight", 0) - d_inner) // 2
    n_scales = _dim(sd, "layers.0.ssm.A_log", 0)

    # layers / n_heads / window 权重里没有信息，只能取 config
    layers = max(1, int(cfg.layers))
    n_heads = int(cfg.n_heads)
    window = int(cfg.window)
    if d_inner % n_heads:
        raise ValueError(f"d_inner={d_inner} 不能被 n_heads={n_heads} 整除")
    head_dim = d_inner // n_heads

    structure = detect_structure(sd)
    kv_out = _dim(sd, "layers.0.kv_proj.weight", 0)
    kv_heads = int(cfg.num_kv_heads)
    if kv_out != 2 * kv_heads * head_dim:
        kv_heads = kv_out // (2 * head_dim)
    if kv_out != 2 * kv_heads * head_dim:
        raise ValueError(f"kv_proj 输出 {kv_out} 与 kv_heads={kv_heads}, head_dim={head_dim} 不一致")
    if n_heads % kv_heads:
        raise ValueError(f"n_heads={n_heads} 不能被 kv_heads={kv_heads} 整除（GQA）")

    # 未支持的开关：明确报错，避免静默导出错误数据
    if cfg.use_mla:
        raise NotImplementedError("MLA 推理端尚未落地，暂不支持导出。")
    if cfg.use_moe or "layers.0.moe.router.weight" in sd:
        raise NotImplementedError("MoE 推理端尚未落地，暂不支持导出。")
    if cfg.early_exit_layers or any(k.startswith("early_heads.") for k in sd):
        raise NotImplementedError("EarlyRise 推理端尚未落地，暂不支持导出。")
    if cfg.use_engram or "engram.table" in sd:
        raise NotImplementedError("Engram 推理端尚未落地，暂不支持导出。")
    if cfg.use_hadamard or "layers.0.mix_x.d" in sd:
        raise NotImplementedError("Hadamard 通道混合推理端尚未落地，暂不支持导出。")

    return {
        "vocab": vocab, "embed": embed, "layers": layers,
        "n_weight_blocks": n_weight_blocks,
        "d_inner": d_inner, "d_state": d_state, "n_scales": n_scales,
        "window": window, "n_heads": n_heads, "kv_heads": kv_heads,
        "head_dim": head_dim, "q_mode": structure["q_mode"],
        "q_rank": structure["q_rank"], "max_seq": int(cfg.max_seq),
        "frozen_state": bool(cfg.frozen_state), "state_bits": int(cfg.state_bits),
        "use_route_gate": bool(cfg.use_route_gate),
        "use_rope": bool(cfg.use_rope), "rope_theta": float(cfg.rope_theta),
        "rope_max": (int(cfg.max_seq) + 64) if cfg.use_rope else 0,
        "signature": cfg.signature(),
        "kernel_version": kernel_info()["version"],
    }


# ---------------------------------------------------------------- 生成

def generate_header(q: dict, scales: dict, meta: dict, out_path: str,
                    vocab_path: Optional[str] = None, bits: int = 8,
                    fp16_head: bool = False) -> dict:
    lines = []
    lines.append("//==========================================")
    lines.append("// Auto-generated Helix model data (CloumiInfer)")
    lines.append("// Architecture: SSM + window attention + gated fusion")
    lines.append(f"// Target: ESP32 / R329 ({'INT4 per-channel' if bits == 4 else 'INT8 per-tensor'} quantized)")
    lines.append(f"// Model signature: {meta['signature']}")
    lines.append(f"// Kernel version:  {meta['kernel_version']}")
    lines.append("//==========================================")
    lines.append("#ifndef HELIX_MODEL_DATA_H")
    lines.append("#define HELIX_MODEL_DATA_H")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f'#define HELIX_MODEL_SIGNATURE "{meta["signature"]}"')
    lines.append(f'#define HELIX_KERNEL_VERSION "{meta["kernel_version"]}"')
    lines.append("")

    V, E, L = meta["vocab"], meta["embed"], meta["layers"]
    NWB = meta["n_weight_blocks"]
    D, N, S = meta["d_inner"], meta["d_state"], meta["n_scales"]
    W, H, KH, hd = meta["window"], meta["n_heads"], meta["kv_heads"], meta["head_dim"]
    QR, M = meta["q_rank"], meta["max_seq"]

    lines.append("// 模型维度")
    lines.append(f"#define HELIX_VOCAB {V}")
    lines.append(f"#define HELIX_EMBED {E}")
    lines.append(f"#define HELIX_LAYERS {L}")
    lines.append(f"#define HELIX_D_STATE {N}")
    lines.append(f"#define HELIX_N_SCALES {S}")
    lines.append(f"#define HELIX_WINDOW {W}")
    lines.append(f"#define HELIX_N_HEADS {H}")
    lines.append(f"#define HELIX_KV_HEADS {KH}")
    lines.append(f"#define HELIX_HEAD_DIM {hd}")
    lines.append(f"#define HELIX_D_INNER {D}")
    lines.append(f"#define HELIX_Q_RANK {QR}")
    lines.append(f"#define HELIX_MAX_SEQ {M}")
    lines.append(f"#define HELIX_FROZEN_STATE {1 if meta['frozen_state'] else 0}")
    lines.append(f"#define HELIX_STATE_BITS {meta['state_bits']}")
    lines.append(f"#define HELIX_ROUTE_GATE {1 if meta['use_route_gate'] else 0}")
    lines.append(f"#define HELIX_WEIGHT_BITS {bits}")
    lines.append(f"#define HELIX_USE_ROPE {1 if meta['use_rope'] else 0}")
    lines.append(f"#define HELIX_ROPE_MAX {meta['rope_max']}")
    lines.append(f"#define HELIX_FP16_HEAD {1 if fp16_head else 0}")
    lines.append("")

    if vocab_path and os.path.exists(vocab_path):
        emit_vocab_table(vocab_path, V, lines)

    wdtype = "uint8_t" if bits == 4 else "int8_t"
    if QR > 0:
        per_layer_mats = [("in_proj", "in_proj.weight"), ("x_proj", "ssm.x_proj.weight"),
                          ("dt_proj", "ssm.dt_proj.weight"), ("q_down", "q_down.weight"),
                          ("q_up", "q_up.weight"), ("kv_proj", "kv_proj.weight"),
                          ("out_proj", "out_proj.weight")]
    else:
        per_layer_mats = [("in_proj", "in_proj.weight"), ("x_proj", "ssm.x_proj.weight"),
                          ("dt_proj", "ssm.dt_proj.weight"), ("q_proj", "q_proj.weight"),
                          ("kv_proj", "kv_proj.weight"), ("out_proj", "out_proj.weight")]
    if meta["use_route_gate"]:
        per_layer_mats.append(("route_gate", "route_gate.gate.weight"))

    total_bytes = 0

    def emit(name, arr, dtype):
        nonlocal total_bytes
        lines.append(array_to_c_string(name, arr, dtype, progmem=True))
        lines.append("")
        if dtype in ("int8_t", "uint8_t"):
            total_bytes += arr.size
        elif dtype in ("int16_t", "uint16_t"):
            total_bytes += arr.size * 2
        else:
            total_bytes += arr.size * 4

    lines.append("// 顶层权重")
    head_dtype = "uint16_t" if fp16_head else wdtype
    emit("helix_tok_emb", q["tok_emb.weight"], head_dtype)
    emit("helix_out_head", q["out_head.weight"], head_dtype)
    emit("helix_ln_final_w", q["ln_final.weight"], "int16_t")
    emit("helix_ln_final_b", q["ln_final.bias"], "int16_t")

    lines.append("// 每层权重")
    for l in range(NWB):
        p = f"layers.{l}."
        for mat, rel in per_layer_mats:
            emit(f"helix_{mat}_l{l}", q[p + rel], wdtype)
        emit(f"helix_dt_bias_l{l}", q[p + "ssm.dt_proj.bias"], "int32_t")
        emit(f"helix_ln_w_l{l}", q[p + "ln.weight"], "int16_t")
        emit(f"helix_ln_b_l{l}", q[p + "ln.bias"], "int16_t")

    lines.append("// SSM 标量参数（float，不量化）")
    a_log = np.stack([q[f"layers.{l % NWB}.ssm.A_log"] for l in range(L)])
    d_mat = np.stack([q[f"layers.{l % NWB}.ssm.D"] for l in range(L)])
    lines.append(_float_array_2d("helix_A_log", a_log))
    lines.append("")
    lines.append(_float_array_2d("helix_D", d_mat))
    lines.append("")

    if meta["use_rope"]:
        emit_rope_table(meta, lines)

    if bits == 4:
        lines.append("// INT4 矩阵 scale（per-channel，每输出行一个）")

        def _emit_scale_arr(name, arr):
            vals = ", ".join(_c_float(s) for s in arr)
            lines.append(f"static const float helix_{name}[{len(arr)}] = {{{vals}}};")

        _emit_scale_arr("tok_emb_scale", scales["tok_emb.weight"])
        _emit_scale_arr("out_head_scale", scales["out_head.weight"])
        for mat, rel in per_layer_mats:
            for l in range(L):
                _emit_scale_arr(f"{mat}_scale_l{l}", scales[f"layers.{l % NWB}.{rel}"])
            names = ", ".join(f"helix_{mat}_scale_l{l}" for l in range(L))
            lines.append(f"static const float* const helix_{mat}_scale[HELIX_LAYERS] = {{{names}}};")
    else:
        lines.append("// INT8 矩阵 scale（per-tensor 对称）")
        if not fp16_head:
            lines.append(f"static const float helix_tok_emb_scale = {_c_float(scales['tok_emb.weight'])};")
            lines.append(f"static const float helix_out_head_scale = {_c_float(scales['out_head.weight'])};")
        for mat, rel in per_layer_mats:
            vals = ", ".join(_c_float(scales[f"layers.{l % NWB}.{rel}"]) for l in range(L))
            lines.append(f"static const float helix_{mat}_scale[HELIX_LAYERS] = {{{vals}}};")
    lines.append("")

    lines.append("// 权重/参数指针数组（按层索引）")
    wptr = "uint8_t" if bits == 4 else "int8_t"
    for mat, rel in per_layer_mats:
        names = ", ".join(f"helix_{mat}_l{l % NWB}" for l in range(L))
        lines.append(f"static const {wptr}* const helix_{mat}_w[HELIX_LAYERS] = {{{names}}};")
    for arr_name, suffix, ctype in (
            ("dt_bias", "helix_dt_bias_l", "int32_t"),
            ("ln_w", "helix_ln_w_l", "int16_t"),
            ("ln_b", "helix_ln_b_l", "int16_t")):
        names = ", ".join(f"{suffix}{l % NWB}" for l in range(L))
        lines.append(f"static const {ctype}* const helix_{arr_name}[HELIX_LAYERS] = {{{names}}};")
    lines.append("")

    lines.append("// ==========================================")
    lines.append(f"// 模型总大小: {total_bytes} bytes ({total_bytes / 1024:.1f} KB)")
    lines.append("#endif")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"path": out_path, "bytes": total_bytes, "meta": meta}


def export_header(src: str, out_path: Optional[str] = None,
                  vocab_path: Optional[str] = None, bits: int = 8,
                  fp16_head: bool = False) -> dict:
    """导出入口：src 为 .pt 或自描述目录。"""
    if fp16_head and bits != 8:
        raise ValueError("fp16_head 仅与 bits=8 配合使用")
    sd, cfg, vocab = _read_source(src, vocab_path)
    meta = build_meta(sd, cfg)
    if not out_path:
        base = src.rstrip("\\/") if os.path.isdir(src) else os.path.splitext(src)[0]
        out_path = base + ".h"
    q, scales = quantize_state_dict(sd, bits=bits, fp16_head=fp16_head)
    info = generate_header(q, scales, meta, out_path, vocab,
                           bits=bits, fp16_head=fp16_head)
    info["quantized"] = len(scales)
    info["vocab"] = vocab
    return info
