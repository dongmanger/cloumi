"""导出 Helix 模型为 ESP32/R329 可用的 C 头文件（INT8 量化）。

把训练好的 Cloumi-V1 系列 Helix checkpoint 转成 helix_model_data.h，
供 helix_inference.h 使用。量化策略与 transformer_inference.h 一致：
  - Linear / Embedding 权重 -> INT8（per-tensor 对称，scale = max_abs/127）
  - LayerNorm weight/bias    -> int16（scale 1/256）
  - bias                     -> int32（scale 1/1024）
  - SSM 的 A_log / D         -> float（参数极小，不量化）

支持新版 Helix 结构（Q/KV 投影拆分 + GQA + FrozenState + RouteGate）：
  - Q 投影：q_down/q_up（低秩）或 q_proj（全秩）
  - K/V 投影：kv_proj（MHA/GQA，kv_heads 个 KV head）
  - RouteGate：route_gate.gate（[1, embed] + sigmoid）
  - FrozenState：只输出 HELIX_FROZEN_STATE / HELIX_STATE_BITS 开关（无额外参数）

未支持（推理端尚未落地，明确报错避免静默导出错误数据）：
  - 旧版 QKV 联合低秩结构（q_up 输出 3*d_inner）
  - MLA（kv_down/k_up/v_up）、MoE（moe.*）、EarlyRise（early_heads.*）

用法（在 g:\\Cloumi 下）：
    python Nucleus/export_helix.py \
      --ckpt models/Cloumi-V1-helix-q8.pt \
      --out  models/Cloumi-V1-helix-q8.h
"""
import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # 使 nucleus 包可导入（脚本可能从任意 cwd 运行）

from nucleus.text.quantize import quantize_tensor, quantize_int4
from nucleus.text.c_serialize import array_to_c_string


def _c_float(v, fmt="%.9g"):
    """把 float 写成合法 C 浮点字面量（保证含小数点或指数，避免 `1f` 这类非法写法）。"""
    s = fmt % float(v)
    if "." not in s and "e" not in s and "E" not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s + "f"


def _float_array_2d(name, data, fmt="%.9g"):
    """把二维 float 数组写成 C 静态数组（高精度，用于 A_log / D）。"""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    lines = [f"static const float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{"]
    for r in range(arr.shape[0]):
        row = ", ".join(_c_float(v, fmt) for v in arr[r])
        lines.append("  {" + row + "},")
    lines.append("};")
    return "\n".join(lines)


def emit_vocab_table(vocab_path, V, lines):
    """把 idx2char 词表导出为 UTF-8 字节表 + 偏移表，供 C 端解码输出文本。"""
    with open(vocab_path, encoding="utf-8") as f:
        idx2char = json.load(f)["idx2char"]

    byte_buf = bytearray()
    offsets = [0]
    for i in range(V):
        text = idx2char.get(str(i), "?")
        byte_buf.extend(text.encode("utf-8"))
        offsets.append(len(byte_buf))

    lines.append("// 词表（UTF-8 字节 + 偏移，用于解码输出文本）")
    lines.append(f"static const uint8_t helix_vocab_bytes[{len(byte_buf)}] PROGMEM = {{")
    line = "  "
    for i, b in enumerate(byte_buf):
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


def emit_rope_table(meta, lines):
    """导出 RoPE 旋转位置编码表（float32 [ROPE_MAX][head_dim//2]，cos/sin 分开）。

    与 helix.py _rope_embed 的数学一致：inv_freq[i] = theta^(-2i/head_dim)，
    cos[pos][i] = cos(pos * inv_freq[i])。表用 float32 由训练端同款公式生成，
    保证 C 端查表与 PyTorch 逐位对齐。
    """
    half = meta["head_dim"] // 2
    rope_max = meta["rope_max"]
    theta = meta["rope_theta"]
    inv_freq = 1.0 / (theta ** (np.arange(0, meta["head_dim"], 2, dtype=np.float32)
                                / float(meta["head_dim"])))
    positions = np.arange(rope_max, dtype=np.float32)
    freqs = np.outer(positions, inv_freq).astype(np.float32)
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    lines.append("// RoPE 旋转位置编码表（float32，[HELIX_ROPE_MAX][HELIX_HEAD_DIM/2]）")
    lines.append(_float_array_2d("helix_rope_cos", cos))
    lines.append("")
    lines.append(_float_array_2d("helix_rope_sin", sin))
    lines.append("")


def quantize_state_dict(sd, bits=8, fp16_head=False):
    """把 state_dict 分类量化。返回 (q_weights, scales)。

    q_weights[key] 已是可直接写 C 的 numpy 数组（int8/int16/int32/float，
    bits=4 时为打包 uint8；fp16_head 时 tok_emb/out_head 为 uint16 半精度位）。
    scales[key] 是矩阵 scale（bits=8 为标量，bits=4 为 per-channel [out] 数组；其余键无 scale）。
    """
    q, scales = {}, {}
    for k, v in sd.items():
        v = v.cpu().numpy()

        # 混合精度：tok_emb / out_head 用 FP16（不量化，保留浮点动态范围，
        # 消除输出头 per-tensor int8 离群值误差导致的 logits 失真/复读）
        if fp16_head and k in ("tok_emb.weight", "out_head.weight"):
            q[k] = v.astype(np.float16).view(np.uint16)
            continue

        # SSM 标量参数：A_log / D 保持 float（参数极小且敏感，不量化）
        if k.endswith("ssm.A_log") or k.endswith("ssm.D"):
            q[k] = v.astype(np.float32)
            continue

        # LayerNorm weight/bias -> int16（scale 1/256）
        if ("ln" in k or k.startswith("ln_final.")) and (k.endswith(".weight") or k.endswith(".bias")):
            scaled = np.clip(np.round(v * 256), -32768, 32767).astype(np.int16)
            q[k] = scaled
            continue

        # 普通 bias（dt_proj.bias）-> int32（scale 1/1024）
        if k.endswith(".bias"):
            scaled = np.clip(np.round(v * 1024), -2147483648, 2147483647).astype(np.int32)
            q[k] = scaled
            continue

        # Linear / Embedding 权重
        if bits == 4:
            qi, scale = quantize_int4(v)    # per-channel：qi 打包 uint8，scale 为 [out]
            q[k] = qi
            scales[k] = scale
        else:
            qi, scale = quantize_tensor(v)  # per-tensor int8
            q[k] = qi.astype(np.int8)
            scales[k] = float(scale)

    return q, scales


def _dim(sd, key, idx):
    return int(sd[key].shape[idx])


def detect_structure(sd):
    """从 state_dict 推断 Q/KV 结构，返回结构描述 dict（供 header 生成用）。

    返回：
      q_mode:  'lowrank'（q_down/q_up）或 'proj'（q_proj）
      q_rank:  Q 低秩 rank（q_mode='proj' 时为 0）
      kv_heads: KV head 数（GQA）
    """
    l0 = "layers.0."
    d_inner = _dim(sd, l0 + "in_proj.weight", 0) // 2

    if l0 + "q_proj.weight" in sd:
        q_mode, q_rank = "proj", 0
    elif l0 + "q_down.weight" in sd:
        q_up_out = _dim(sd, l0 + "q_up.weight", 0)
        if q_up_out == 3 * d_inner:
            raise NotImplementedError(
                "检测到旧版 QKV 联合低秩结构（q_up 输出 = 3*d_inner）。"
                "该结构已废弃（qkv_rank 语义变更），请用新版结构重新训练，"
                "详见 ARCHITECTURE.md §6。"
            )
        q_mode, q_rank = "lowrank", _dim(sd, l0 + "q_down.weight", 0)
    else:
        raise NotImplementedError("无法识别 Q 投影结构（缺少 q_proj / q_down）")

    if l0 + "kv_down.weight" in sd:
        raise NotImplementedError("MLA（kv_down/k_up/v_up）推理端尚未落地，暂不支持导出。")
    if l0 + "kv_proj.weight" not in sd:
        raise NotImplementedError("无法识别 K/V 投影结构（缺少 kv_proj）")

    return {"q_mode": q_mode, "q_rank": q_rank}


def generate_helix_header(q, scales, meta, output_path, vocab_path=None, bits=8, fp16_head=False):
    lines = []
    lines.append("//==========================================")
    lines.append("// Auto-generated Helix model data (Nucleus)")
    lines.append("// Architecture: SSM + window attention + gated fusion")
    lines.append(f"// Target: ESP32 / R329 ({'INT4 per-channel' if bits == 4 else 'INT8 per-tensor'} quantized)")
    lines.append("//==========================================")
    lines.append("#ifndef HELIX_MODEL_DATA_H")
    lines.append("#define HELIX_MODEL_DATA_H")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")

    V, E, L = meta["vocab"], meta["embed"], meta["layers"]
    NWB = meta.get("n_weight_blocks", L)
    D, N, S = meta["d_inner"], meta["d_state"], meta["n_scales"]
    W, H, KH, hd = meta["window"], meta["n_heads"], meta["kv_heads"], meta["head_dim"]
    QR, M = meta["q_rank"], meta["max_seq"]
    frozen, state_bits = meta.get("frozen_state", False), meta.get("state_bits", 8)
    route_gate = meta.get("use_route_gate", False)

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
    lines.append(f"#define HELIX_FROZEN_STATE {1 if frozen else 0}")
    lines.append(f"#define HELIX_STATE_BITS {state_bits}")
    lines.append(f"#define HELIX_ROUTE_GATE {1 if route_gate else 0}")
    lines.append(f"#define HELIX_WEIGHT_BITS {bits}")
    lines.append(f"#define HELIX_USE_ROPE {1 if meta.get('use_rope', False) else 0}")
    lines.append(f"#define HELIX_ROPE_MAX {meta.get('rope_max', 0)}")
    lines.append(f"#define HELIX_FP16_HEAD {1 if fp16_head else 0}")
    lines.append("")

    # ---- 词表（可选，用于解码输出文本） ----
    if vocab_path and os.path.exists(vocab_path):
        emit_vocab_table(vocab_path, V, lines)

    wdtype = "uint8_t" if bits == 4 else "int8_t"

    # ---- 每层矩阵清单（Q 低秩 / 全秩 + 可选 RouteGate） ----
    if QR > 0:
        per_layer_mats = [("in_proj", "in_proj.weight"), ("x_proj", "ssm.x_proj.weight"),
                          ("dt_proj", "ssm.dt_proj.weight"), ("q_down", "q_down.weight"),
                          ("q_up", "q_up.weight"), ("kv_proj", "kv_proj.weight"),
                          ("out_proj", "out_proj.weight")]
    else:
        per_layer_mats = [("in_proj", "in_proj.weight"), ("x_proj", "ssm.x_proj.weight"),
                          ("dt_proj", "ssm.dt_proj.weight"), ("q_proj", "q_proj.weight"),
                          ("kv_proj", "kv_proj.weight"), ("out_proj", "out_proj.weight")]
    if route_gate:
        per_layer_mats.append(("route_gate", "route_gate.gate.weight"))

    total_flash = 0

    def emit(name, arr, dtype):
        nonlocal total_flash
        lines.append(array_to_c_string(name, arr, dtype, progmem=True))
        lines.append("")
        if dtype in ("int8_t", "uint8_t"):
            total_flash += arr.size
        elif dtype in ("int16_t", "uint16_t"):
            total_flash += arr.size * 2
        else:
            total_flash += arr.size * 4

    # ---- 顶层 ----
    lines.append("// 顶层权重")
    if fp16_head:
        emit("helix_tok_emb", q["tok_emb.weight"], "uint16_t")
        emit("helix_out_head", q["out_head.weight"], "uint16_t")
    else:
        emit("helix_tok_emb", q["tok_emb.weight"], wdtype)
        emit("helix_out_head", q["out_head.weight"], wdtype)
    emit("helix_ln_final_w", q["ln_final.weight"], "int16_t")
    emit("helix_ln_final_b", q["ln_final.bias"], "int16_t")

    # ---- 每层 ----
    lines.append("// 每层权重")
    for l in range(NWB):
        p = f"layers.{l}."
        for mat, rel in per_layer_mats:
            emit(f"helix_{mat}_l{l}", q[p + rel], wdtype)
        emit(f"helix_dt_bias_l{l}", q[p + "ssm.dt_proj.bias"], "int32_t")
        emit(f"helix_ln_w_l{l}", q[p + "ln.weight"], "int16_t")
        emit(f"helix_ln_b_l{l}", q[p + "ln.bias"], "int16_t")

    # ---- SSM 标量参数（float，二维数组） ----
    lines.append("// SSM 标量参数（float，不量化）")
    a_log = np.stack([q[f"layers.{l % NWB}.ssm.A_log"] for l in range(L)])
    d_mat = np.stack([q[f"layers.{l % NWB}.ssm.D"] for l in range(L)])
    lines.append(_float_array_2d("helix_A_log", a_log))
    lines.append("")
    lines.append(_float_array_2d("helix_D", d_mat))
    lines.append("")

    # ---- RoPE 旋转位置编码表（use_rope 时） ----
    if meta.get("use_rope", False):
        emit_rope_table(meta, lines)

    # ---- scale ----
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

    # ---- 指针数组（按层索引，供 helix_inference.h 直接访问） ----
    lines.append("// 权重/参数指针数组（按层索引）")
    wptr = "uint8_t" if bits == 4 else "int8_t"
    for mat, rel in per_layer_mats:
        names = ", ".join(f"helix_{mat}_l{l % NWB}" for l in range(L))
        lines.append(f"static const {wptr}* const helix_{mat}_w[HELIX_LAYERS] = {{{names}}};")
    lines.append(f"static const int32_t* const helix_dt_bias[HELIX_LAYERS] = "
                 f"{{{', '.join(f'helix_dt_bias_l{l % NWB}' for l in range(L))}}};")
    lines.append(f"static const int16_t* const helix_ln_w[HELIX_LAYERS] = "
                 f"{{{', '.join(f'helix_ln_w_l{l % NWB}' for l in range(L))}}};")
    lines.append(f"static const int16_t* const helix_ln_b[HELIX_LAYERS] = "
                 f"{{{', '.join(f'helix_ln_b_l{l % NWB}' for l in range(L))}}};")
    lines.append("")

    lines.append("// ==========================================")
    lines.append(f"// 模型总大小: {total_flash} bytes ({total_flash/1024:.1f} KB)")
    lines.append("#endif")
    lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[Header] 已生成: {output_path} ({total_flash/1024:.1f} KB)")


def main():
    p = argparse.ArgumentParser(description="导出 Helix 模型为 C 头文件")
    p.add_argument("--ckpt", required=True, help="Cloumi-V1 系列 checkpoint（.pt）")
    p.add_argument("--out", default="", help="输出 C 头路径（默认与 ckpt 同名 .h）")
    p.add_argument("--n-heads", type=int, default=4, help="窗口注意力头数（默认 4，需与训练一致）")
    p.add_argument("--window", type=int, default=16, help="窗口大小（默认 16，需与训练一致）")
    p.add_argument("--vocab", default="", help="词表 JSON 路径（默认与 ckpt 同名 .vocab.json，用于导出解码表）")
    p.add_argument("--bits", type=int, default=8, choices=(4, 8), help="权重量化位数（8=INT8 per-tensor，4=INT4 per-channel）")
    p.add_argument("--fp16-head", action="store_true", help="混合精度：tok_emb/out_head 用 FP16（其余 INT8），消除输出头 per-tensor 量化误差导致的复读")
    args = p.parse_args()
    if args.fp16_head and args.bits != 8:
        p.error("--fp16-head 仅与 --bits 8 配合使用")

    ckpt = __import__("torch").load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]

    # 从 state_dict 推断维度（最健壮，不依赖训练端超参）
    vocab = _dim(sd, "tok_emb.weight", 0)
    embed = _dim(sd, "tok_emb.weight", 1)
    n_weight_blocks = 0
    while f"layers.{n_weight_blocks}.in_proj.weight" in sd:
        n_weight_blocks += 1
    # 实际层数优先取 checkpoint 元数据（shared layers 时权重只有 1 组，但层数 > 1）
    layers = int(ckpt.get("layers", n_weight_blocks))
    d_inner = _dim(sd, "layers.0.in_proj.weight", 0) // 2
    d_state = (_dim(sd, "layers.0.ssm.x_proj.weight", 0) - d_inner) // 2
    n_scales = _dim(sd, "layers.0.ssm.A_log", 0)
    max_seq = ckpt.get("max_seq", 96)

    # 优先从 checkpoint 元数据读取训练时超参（旧 ckpt 缺失时回退命令行默认）
    n_heads = int(ckpt.get("n_heads", args.n_heads))
    window = int(ckpt.get("window", args.window))
    head_dim = d_inner // n_heads
    assert d_inner % n_heads == 0, f"d_inner={d_inner} 不能被 n_heads={n_heads} 整除"

    # 结构检测：Q/KV 拆分方式 + GQA kv_heads
    structure = detect_structure(sd)
    q_mode, q_rank = structure["q_mode"], structure["q_rank"]

    # kv_heads：优先元数据；否则从 kv_proj 输出维度反推
    kv_heads = ckpt.get("kv_heads")
    kv_out = _dim(sd, "layers.0.kv_proj.weight", 0)
    if kv_heads is None:
        kv_heads = kv_out // (2 * head_dim)
    else:
        kv_heads = int(kv_heads)
    assert kv_out == 2 * kv_heads * head_dim, (
        f"kv_proj 输出 {kv_out} 与 kv_heads={kv_heads}, head_dim={head_dim} 不一致"
    )
    assert n_heads % kv_heads == 0, f"n_heads={n_heads} 不能被 kv_heads={kv_heads} 整除（GQA）"

    frozen_state = bool(ckpt.get("frozen_state", False))
    state_bits = int(ckpt.get("state_bits", 8))
    use_route_gate = bool(ckpt.get("use_route_gate", False))
    use_rope = bool(ckpt.get("use_rope", False))
    rope_theta = float(ckpt.get("rope_theta", 10000.0))

    # 未支持的开关：明确报错，避免静默导出错误数据
    if ckpt.get("use_mla", False):
        raise NotImplementedError("MLA 推理端尚未落地，暂不支持导出。")
    if ckpt.get("use_moe", False):
        raise NotImplementedError("MoE 推理端尚未落地，暂不支持导出。")
    if ckpt.get("early_exit_layers"):
        raise NotImplementedError("EarlyRise 推理端尚未落地，暂不支持导出。")
    if ckpt.get("use_engram", False) or "engram.table" in sd:
        raise NotImplementedError("Engram 推理端尚未落地，暂不支持导出（避免静默丢弃查表贡献）。")
    if ckpt.get("use_hadamard", False) or "layers.0.mix_x.d" in sd:
        raise NotImplementedError("Hadamard 通道混合推理端尚未落地，暂不支持导出。")
    # 结构层面兜底（即使元数据缺失）
    if "layers.0.moe.router.weight" in sd:
        raise NotImplementedError("MoE 权重存在，但推理端尚未落地。")
    if "layers.0.early_heads" in sd or any(k.startswith("early_heads.") for k in sd):
        raise NotImplementedError("EarlyRise 早退头存在，但推理端尚未落地。")

    rope_max = (max_seq + 64) if use_rope else 0
    meta = {
        "vocab": vocab, "embed": embed, "layers": layers,
        "n_weight_blocks": n_weight_blocks,
        "d_inner": d_inner, "d_state": d_state, "n_scales": n_scales,
        "window": window, "n_heads": n_heads, "kv_heads": kv_heads,
        "head_dim": head_dim, "q_mode": q_mode, "q_rank": q_rank,
        "max_seq": max_seq, "frozen_state": frozen_state,
        "state_bits": state_bits, "use_route_gate": use_route_gate,
        "use_rope": use_rope, "rope_theta": rope_theta, "rope_max": rope_max,
    }
    print(f"[模型] vocab={vocab} embed={embed} layers={layers} "
          f"(weight_blocks={n_weight_blocks}) "
          f"d_inner={d_inner} d_state={d_state} n_heads={n_heads} kv_heads={kv_heads} "
          f"head_dim={head_dim} q_rank={q_rank}")

    q, scales = quantize_state_dict(sd, bits=args.bits, fp16_head=args.fp16_head)
    print(f"[量化] {len(q)} 张量，{'INT4' if args.bits == 4 else 'INT8'} 矩阵 {len(scales)} 个")

    out = args.out or (os.path.splitext(args.ckpt)[0] + ".h")
    vocab_path = args.vocab or (args.ckpt + ".vocab.json")
    generate_helix_header(q, scales, meta, out, vocab_path, bits=args.bits, fp16_head=args.fp16_head)


if __name__ == "__main__":
    main()
