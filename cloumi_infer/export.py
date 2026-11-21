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


def _float_array_1d(name, data, fmt="%.9g", per_line=8) -> str:
    arr = np.asarray(data, dtype=np.float32).reshape(-1)
    lines = [f"static const float {name}[{arr.size}] = {{"]
    for i in range(0, arr.size, per_line):
        row = ", ".join(_c_float(v, fmt) for v in arr[i:i + per_line])
        lines.append("  " + row + ",")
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

def _is_aux_int8(key: str) -> bool:
    """附属结构（MoE 专家 / PFC / RWKV-CM / Engram 表 / 早退头）固定 INT8 per-tensor。

    这些权重多为 3D 或查表结构，INT4 per-channel 的打包方式不适用；
    而且它们本身占比较小，INT8 的精度收益更重要。
    """
    return (key == "engram.table" or key.startswith("early_heads.")
            or ".moe." in key or ".pfc." in key or ".cm_" in key
            or ".memory." in key)


def _quantize_rows(v: np.ndarray) -> tuple:
    """逐行（每行一个 scale）INT8 对称量化，用于 Engram 查表。"""
    v = np.asarray(v, dtype=np.float32)
    qmax = 127.0
    scale = np.max(np.abs(v), axis=1) / qmax
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    qi = np.clip(np.round(v / scale[:, None]), -127, 127).astype(np.int8)
    return qi, scale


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

        # Hadamard 的对角缩放参数很小，保留 float 以贴合训练数值
        if k.endswith("mix_x.d") or k.endswith("mix_z.d") or k.endswith("out_mix.d"):
            q[k] = v.astype(np.float32)
            continue

        # Neuromod 的 gain/bias 是 4×D 极小参数，且推理要求调制可精确复现
        if ".mod_scale." in k:
            q[k] = v.astype(np.float32)
            continue

        # MoE 专家：[E, in, out] -> [E, out, in]，逐专家 per-tensor 量化
        if k.endswith("moe.w1") or k.endswith("moe.w2"):
            v = np.ascontiguousarray(np.transpose(v, (0, 2, 1)))
            qi = np.empty(v.shape, dtype=np.int8)
            sc = np.empty(v.shape[0], dtype=np.float32)
            for e in range(v.shape[0]):
                qi[e], sc[e] = quantize_tensor(v[e])
            q[k], scales[k] = qi, sc
            continue

        # Engram 表：逐 slot（行）量化，减少共享 scale 的记忆失真
        if k == "engram.table":
            q[k], scales[k] = _quantize_rows(v)
            continue

        if ("ln" in k or k.startswith("ln_final.")) and (k.endswith(".weight") or k.endswith(".bias")):
            q[k] = np.clip(np.round(v * 256), -32768, 32767).astype(np.int16)
            continue

        if k.endswith(".bias"):
            q[k] = np.clip(np.round(v * 1024), -2147483648, 2147483647).astype(np.int32)
            continue

        if _is_aux_int8(k):
            qi, scale = quantize_tensor(v)
            q[k] = qi.astype(np.int8)
            scales[k] = float(scale)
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
    """从 state_dict 推断主骨干与附属结构的真实形态（以权重为准）。"""
    l0 = "layers.0."
    d_inner = _dim(sd, l0 + "in_proj.weight", 0) // 2 if l0 + "in_proj.weight" in sd else \
        _dim(sd, l0 + "mix_x.d", 0)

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
        kv_mode, kv_rank = "mla", _dim(sd, l0 + "kv_down.weight", 0)
        if l0 + "k_up.weight" not in sd or l0 + "v_up.weight" not in sd:
            raise ValueError("MLA 结构缺少 k_up / v_up 权重")
    elif l0 + "kv_proj.weight" in sd:
        kv_mode, kv_rank = "proj", 0
    else:
        raise NotImplementedError("无法识别 K/V 投影结构（缺少 kv_proj / kv_down）")

    hadamard = l0 + "mix_x.d" in sd
    if hadamard and (l0 + "in_proj.weight" in sd or l0 + "out_proj.weight" in sd):
        raise ValueError("Hadamard 通道混合不应与 in_proj / out_proj 同时存在")

    moe = l0 + "moe.router.weight" in sd
    moe_experts = _dim(sd, l0 + "moe.router.weight", 0) if moe else 0
    moe_hidden = _dim(sd, l0 + "moe.w1", 2) if moe else 0
    pfc = l0 + "pfc.proj.weight" in sd
    rwkv = l0 + "cm_r.weight" in sd

    engram = "engram.table" in sd
    engram_slots = _dim(sd, "engram.table", 0) if engram else 0

    early = sorted(int(k.split(".")[1]) for k in sd
                   if k.startswith("early_heads.") and k.endswith(".weight"))

    memory = l0 + "memory.q_proj.weight" in sd
    mem_static = _dim(sd, l0 + "memory.static_k", 0) if memory and \
        l0 + "memory.static_k" in sd else 0
    msm = l0 + "msm.q_proj.weight" in sd
    neuromod = l0 + "mod_scale.gain" in sd

    return {
        "q_mode": q_mode, "q_rank": q_rank,
        "kv_mode": kv_mode, "kv_rank": kv_rank,
        "hadamard": hadamard, "moe": moe,
        "moe_experts": moe_experts, "moe_hidden": moe_hidden,
        "pfc": pfc, "rwkv_cm": rwkv,
        "engram": engram, "engram_slots": engram_slots,
        "early_layers": early,
        "memory": memory, "mem_static": mem_static,
        "msm": msm, "neuromod": neuromod,
    }


def build_meta(sd: dict, cfg: ModelConfig) -> dict:
    """合并 config 与权重形状，冲突以权重为准，返回导出用元数据。"""
    vocab = _dim(sd, "tok_emb.weight", 0)
    embed = _dim(sd, "tok_emb.weight", 1)
    structure = detect_structure(sd)

    # 权重块数：以每层必有的 ssm.x_proj 计（Hadamard 结构没有 in_proj）
    n_weight_blocks = 0
    while f"layers.{n_weight_blocks}.ssm.x_proj.weight" in sd:
        n_weight_blocks += 1
    if not n_weight_blocks:
        raise ValueError("state_dict 缺少 layers.0.ssm.x_proj.weight")

    if structure["hadamard"]:
        d_inner = embed                      # HadamardMix 要求 d_inner == embed
    elif "layers.0.in_proj.weight" in sd:
        d_inner = _dim(sd, "layers.0.in_proj.weight", 0) // 2
    else:
        d_inner = _dim(sd, "layers.0.q_proj.weight", 0)
    d_state = (_dim(sd, "layers.0.ssm.x_proj.weight", 0) - d_inner) // 2
    n_scales = _dim(sd, "layers.0.ssm.A_log", 0)

    # layers / n_heads / window 权重里没有信息，只能取 config
    layers = max(1, int(cfg.layers))
    n_heads = int(cfg.n_heads)
    window = int(cfg.window)
    if d_inner % n_heads:
        raise ValueError(f"d_inner={d_inner} 不能被 n_heads={n_heads} 整除")
    head_dim = d_inner // n_heads

    # K/V 头数：普通 kv_proj 输出 2*K*D（K/V 拼接），MLA 的 k_up 只输出 K
    if structure["kv_mode"] == "mla":
        kv_out = _dim(sd, "layers.0.k_up.weight", 0)
        kv_mult = 1
    else:
        kv_out = _dim(sd, "layers.0.kv_proj.weight", 0)
        kv_mult = 2
    kv_heads = int(cfg.num_kv_heads)
    if kv_out != kv_mult * kv_heads * head_dim:
        kv_heads = kv_out // (kv_mult * head_dim)
    if kv_out != kv_mult * kv_heads * head_dim:
        raise ValueError(f"K/V 输出 {kv_out} 与 kv_heads={kv_heads}, head_dim={head_dim} 不一致")
    if n_heads % kv_heads:
        raise ValueError(f"n_heads={n_heads} 不能被 kv_heads={kv_heads} 整除（GQA）")

    if structure["hadamard"] and d_inner != embed:
        raise ValueError(f"Hadamard 要求 d_inner==embed，当前 {d_inner}!={embed}")
    if structure["hadamard"] and (embed & (embed - 1)):
        raise ValueError(f"Hadamard 要求 embed 为 2 的幂，当前 {embed}")
    if structure["moe"] and structure["hadamard"]:
        raise ValueError("MoE 与 Hadamard 通道混合互斥，不能同时导出")
    if structure["moe"] and structure["moe_experts"] != int(cfg.n_experts):
        raise ValueError(f"MoE 专家数权重={structure['moe_experts']} 与 config={cfg.n_experts} 不一致")

    # config 声明了附属结构但权重缺失 -> 明确报错，避免静默导出残缺模型
    if cfg.use_mla and structure["kv_mode"] != "mla":
        raise ValueError("config.use_mla=True 但权重缺少 kv_down/k_up/v_up")
    if cfg.use_moe != structure["moe"]:
        raise ValueError(f"config.use_moe={cfg.use_moe} 与权重（moe.router={'有' if structure['moe'] else '无'}）不一致")
    if cfg.use_hadamard != structure["hadamard"]:
        raise ValueError(f"config.use_hadamard={cfg.use_hadamard} 与权重（mix_x.d={'有' if structure['hadamard'] else '无'}）不一致")
    if cfg.use_engram != structure["engram"]:
        raise ValueError(f"config.use_engram={cfg.use_engram} 与权重（engram.table={'有' if structure['engram'] else '无'}）不一致")
    if tuple(int(x) for x in cfg.early_exit_layers) != tuple(structure["early_layers"]):
        raise ValueError(f"config.early_exit_layers={list(cfg.early_exit_layers)} 与权重早退头 {structure['early_layers']} 不一致")
    for flag, present, label in (("use_pfc_gate", structure["pfc"], "pfc.proj"),
                                 ("use_rwkv_cm", structure["rwkv_cm"], "cm_r"),
                                 ("use_memory", structure["memory"], "memory.q_proj"),
                                 ("use_neuromod", structure["neuromod"], "mod_scale.gain")):
        if bool(getattr(cfg, flag)) != bool(present):
            raise ValueError(f"config.{flag} 与权重 {label} 不一致")
    if cfg.use_msm != structure["msm"]:
        raise ValueError(f"config.use_msm={cfg.use_msm} 与权重（msm.q_proj={'有' if structure['msm'] else '无'}）不一致")
    if cfg.use_msm:
        hd_mem = d_inner // int(cfg.msm_heads)
        per_layer = int(cfg.msm_blocks) * int(cfg.msm_heads) * hd_mem * hd_mem * 4 * 2
        raise NotImplementedError(
            f"MSM 的 C 端状态过大：每层约 {per_layer / 1048576:.1f} MB（M+Z），"
            f"{layers} 层共约 {per_layer * layers / 1048576:.1f} MB，超出边缘内存预算。"
            "请关闭 use_msm 再导出；Python 后端已完整支持 MSM。")

    # MoE 专家权重的隐藏维（以 w1 第 2 维为准）
    moe_hidden = structure["moe_hidden"]
    if structure["moe"] and moe_hidden != int(d_inner * cfg.moe_ffn_mult):
        raise ValueError(f"MoE hidden={moe_hidden} 与 d_inner*moe_ffn_mult="
                         f"{int(d_inner * cfg.moe_ffn_mult)} 不一致")

    # 显式记忆槽：静态槽行数来自权重，动态槽数/头数/stride 只能取 config
    mem_static = structure["mem_static"]
    mem_dyn = int(cfg.n_mem_dyn) if structure["memory"] else 0
    mem_heads = int(cfg.n_mem_heads) if structure["memory"] else 0
    if structure["memory"]:
        if mem_static and mem_static != int(cfg.n_mem_static):
            raise ValueError(f"memory.static_k 行数={mem_static} 与 config.n_mem_static="
                             f"{cfg.n_mem_static} 不一致")
        if d_inner % mem_heads:
            raise ValueError(f"d_inner={d_inner} 不能被 n_mem_heads={mem_heads} 整除")
        if int(cfg.mem_stride) < 1:
            raise ValueError(f"mem_stride 必须 >= 1，当前 {cfg.mem_stride}")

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
        # ---- 附属结构 ----
        "kv_mode": structure["kv_mode"], "kv_rank": structure["kv_rank"],
        "use_mla": structure["kv_mode"] == "mla",
        "use_hadamard": structure["hadamard"],
        "use_moe": structure["moe"], "moe_experts": structure["moe_experts"],
        "moe_hidden": moe_hidden, "moe_top_k": int(cfg.moe_top_k),
        "use_pfc": structure["pfc"], "use_rwkv_cm": structure["rwkv_cm"],
        "use_engram": structure["engram"], "engram_slots": structure["engram_slots"],
        "engram_gram": 2,
        "use_memory": structure["memory"], "mem_static": mem_static,
        "mem_dyn": mem_dyn, "mem_heads": mem_heads, "mem_stride": int(cfg.mem_stride),
        "use_neuromod": structure["neuromod"], "n_mod": 4,
        "early_layers": structure["early_layers"],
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
    # ---- 附属结构 ----
    lines.append(f"#define HELIX_KV_MODE {1 if meta['kv_mode'] == 'mla' else 0}")
    lines.append(f"#define HELIX_KV_RANK {meta['kv_rank']}")
    lines.append(f"#define HELIX_USE_HADAMARD {1 if meta['use_hadamard'] else 0}")
    lines.append(f"#define HELIX_USE_MOE {1 if meta['use_moe'] else 0}")
    if meta["use_moe"]:
        lines.append(f"#define HELIX_MOE_EXPERTS {meta['moe_experts']}")
        lines.append(f"#define HELIX_MOE_TOP_K {meta['moe_top_k']}")
        lines.append(f"#define HELIX_MOE_HIDDEN {meta['moe_hidden']}")
    lines.append(f"#define HELIX_USE_PFC {1 if meta['use_pfc'] else 0}")
    lines.append(f"#define HELIX_USE_RWKV_CM {1 if meta['use_rwkv_cm'] else 0}")
    lines.append(f"#define HELIX_USE_ENGRAM {1 if meta['use_engram'] else 0}")
    if meta["use_engram"]:
        lines.append(f"#define HELIX_ENGRAM_SLOTS {meta['engram_slots']}")
        lines.append(f"#define HELIX_ENGRAM_NGRAM {meta['engram_gram']}")
    lines.append(f"#define HELIX_EARLY_EXITS {len(meta['early_layers'])}")
    lines.append(f"#define HELIX_USE_MEMORY {1 if meta['use_memory'] else 0}")
    if meta["use_memory"]:
        lines.append(f"#define HELIX_MEM_STATIC {meta['mem_static']}")
        lines.append(f"#define HELIX_MEM_DYN {meta['mem_dyn']}")
        lines.append(f"#define HELIX_MEM_HEADS {meta['mem_heads']}")
        lines.append(f"#define HELIX_MEM_STRIDE {meta['mem_stride']}")
    lines.append(f"#define HELIX_USE_NEUROMOD {1 if meta['use_neuromod'] else 0}")
    if meta["use_neuromod"]:
        lines.append(f"#define HELIX_N_MOD {meta['n_mod']}")
    lines.append("#define HELIX_AUX_BITS 8  // 附属权重（MoE/PFC/CM/Engram/早退头/Memory）固定 INT8 per-tensor")
    lines.append("")

    if vocab_path and os.path.exists(vocab_path):
        emit_vocab_table(vocab_path, V, lines)

    wdtype = "uint8_t" if bits == 4 else "int8_t"
    per_layer_mats = []
    if not meta["use_hadamard"]:
        per_layer_mats.append(("in_proj", "in_proj.weight"))
    per_layer_mats += [("x_proj", "ssm.x_proj.weight"), ("dt_proj", "ssm.dt_proj.weight")]
    if QR > 0:
        per_layer_mats += [("q_down", "q_down.weight"), ("q_up", "q_up.weight")]
    else:
        per_layer_mats.append(("q_proj", "q_proj.weight"))
    if meta["kv_mode"] == "mla":
        per_layer_mats += [("kv_down", "kv_down.weight"),
                           ("k_up", "k_up.weight"), ("v_up", "v_up.weight")]
    else:
        per_layer_mats.append(("kv_proj", "kv_proj.weight"))
    if not meta["use_hadamard"]:
        per_layer_mats.append(("out_proj", "out_proj.weight"))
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

    if meta["use_hadamard"]:
        lines.append("// Hadamard 通道混合对角缩放（float，不量化；两次 WHT 间乘 d）")
        for l in range(NWB):
            p = f"layers.{l}."
            for mat in ("mix_x", "mix_z", "out_mix"):
                emit(f"helix_{mat}_d_l{l}", q[p + mat + ".d"], "float")
        lines.append("")

    EX = meta["moe_experts"] if meta["use_moe"] else 0
    if meta["use_moe"]:
        lines.append("// MoE 专家权重（固定 INT8 per-tensor，w1/w2 已转成 [out][in]）")
        for l in range(NWB):
            p = f"layers.{l}."
            emit(f"helix_moe_router_l{l}", q[p + "moe.router.weight"], "int8_t")
            for e in range(EX):
                emit(f"helix_moe_w1_l{l}_e{e}", q[p + "moe.w1"][e], "int8_t")
                emit(f"helix_moe_w2_l{l}_e{e}", q[p + "moe.w2"][e], "int8_t")
            if meta["use_pfc"]:
                emit(f"helix_pfc_l{l}", q[p + "pfc.proj.weight"], "int8_t")
        lines.append("")

    if meta["use_rwkv_cm"]:
        lines.append("// RWKV-CM 通道混合（sigmoid/relu^2 门控，INT8 per-tensor）")
        for l in range(NWB):
            p = f"layers.{l}."
            for mat in ("cm_r", "cm_k", "cm_v"):
                emit(f"helix_{mat}_l{l}", q[p + mat + ".weight"], "int8_t")
        lines.append("")

    if meta["use_engram"]:
        lines.append("// Engram 哈希 n-gram 记忆表（INT8 per-tensor，行=slot）")
        emit("helix_engram_table", q["engram.table"], "int8_t")
        lines.append("")

    if meta["early_layers"]:
        lines.append("// EarlyRise 早退头（INT8 per-tensor；按层号命名）")
        for l in meta["early_layers"]:
            emit(f"helix_early_head_l{l}", q[f"early_heads.{l}.weight"], "int8_t")
        lines.append("")

    if meta["use_memory"]:
        lines.append("// 显式记忆槽（B1 静态 key/value + B2 动态环形槽，INT8 per-tensor）")
        for l in range(NWB):
            p = f"layers.{l}.memory."
            emit(f"helix_mem_q_l{l}", q[p + "q_proj.weight"], "int8_t")
            if meta["mem_static"]:
                emit(f"helix_mem_sk_l{l}", q[p + "static_k"], "int8_t")
                emit(f"helix_mem_sv_l{l}", q[p + "static_v"], "int8_t")
            emit(f"helix_mem_dk_l{l}", q[p + "dyn_k.weight"], "int8_t")
            emit(f"helix_mem_dv_l{l}", q[p + "dyn_v.weight"], "int8_t")
        lines.append("")

    if meta["use_neuromod"]:
        lines.append("// Neuromod 逐层调质增益/偏置（float，4×D，量级极小需保精度）")
        for l in range(NWB):
            p = f"layers.{l}.mod_scale."
            emit(f"helix_nd_gain_l{l}", q[p + "gain"], "float")
            emit(f"helix_nd_bias_l{l}", q[p + "bias"], "float")
        lines.append("")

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

    # ---- 附属结构的 scale 与按层指针 ----
    if meta["use_moe"]:
        lines.append("// MoE / PFC scale（INT8 per-tensor；w1/w2 每个专家一份）")
        for l in range(NWB):
            p = f"layers.{l}."
            lines.append(f"static const float helix_moe_router_scale_l{l} = "
                         f"{_c_float(scales[p + 'moe.router.weight'])};")
            for e in range(EX):
                lines.append(f"static const float helix_moe_w1_scale_l{l}_e{e} = "
                             f"{_c_float(scales[p + 'moe.w1'][e])};")
                lines.append(f"static const float helix_moe_w2_scale_l{l}_e{e} = "
                             f"{_c_float(scales[p + 'moe.w2'][e])};")
            if meta["use_pfc"]:
                lines.append(f"static const float helix_pfc_scale_l{l} = "
                             f"{_c_float(scales[p + 'pfc.proj.weight'])};")
        rows = []
        for l in range(L):
            b = l % NWB
            rows.append("{" + ", ".join(f"helix_moe_w1_l{b}_e{e}" for e in range(EX)) + "}")
        lines.append(f"static const int8_t* const helix_moe_w1_w[HELIX_LAYERS][HELIX_MOE_EXPERTS] = {{\n  "
                     + ",\n  ".join(rows) + "\n};")
        rows = []
        for l in range(L):
            b = l % NWB
            rows.append("{" + ", ".join(f"helix_moe_w2_l{b}_e{e}" for e in range(EX)) + "}")
        lines.append(f"static const int8_t* const helix_moe_w2_w[HELIX_LAYERS][HELIX_MOE_EXPERTS] = {{\n  "
                     + ",\n  ".join(rows) + "\n};")
        rows = []
        for l in range(L):
            b = l % NWB
            rows.append("{" + ", ".join(f"helix_moe_w1_scale_l{b}_e{e}" for e in range(EX)) + "}")
        lines.append(f"static const float helix_moe_w1_scale[HELIX_LAYERS][HELIX_MOE_EXPERTS] = {{\n  "
                     + ",\n  ".join(rows) + "\n};")
        rows = []
        for l in range(L):
            b = l % NWB
            rows.append("{" + ", ".join(f"helix_moe_w2_scale_l{b}_e{e}" for e in range(EX)) + "}")
        lines.append(f"static const float helix_moe_w2_scale[HELIX_LAYERS][HELIX_MOE_EXPERTS] = {{\n  "
                     + ",\n  ".join(rows) + "\n};")
        vals = ", ".join(f"helix_moe_router_l{l % NWB}" for l in range(L))
        lines.append(f"static const int8_t* const helix_moe_router_w[HELIX_LAYERS] = {{{vals}}};")
        vals = ", ".join(f"helix_moe_router_scale_l{l % NWB}" for l in range(L))
        lines.append(f"static const float helix_moe_router_scale[HELIX_LAYERS] = {{{vals}}};")
        if meta["use_pfc"]:
            vals = ", ".join(f"helix_pfc_l{l % NWB}" for l in range(L))
            lines.append(f"static const int8_t* const helix_pfc_w[HELIX_LAYERS] = {{{vals}}};")
            vals = ", ".join(f"helix_pfc_scale_l{l % NWB}" for l in range(L))
            lines.append(f"static const float helix_pfc_scale[HELIX_LAYERS] = {{{vals}}};")
        lines.append("")

    if meta["use_rwkv_cm"]:
        lines.append("// RWKV-CM 按层指针与 scale")
        for mat in ("cm_r", "cm_k", "cm_v"):
            vals = ", ".join(f"helix_{mat}_l{l % NWB}" for l in range(L))
            lines.append(f"static const int8_t* const helix_{mat}_w[HELIX_LAYERS] = {{{vals}}};")
            vals = ", ".join(_c_float(scales[f"layers.{l % NWB}.{mat}.weight"])
                             for l in range(L))
            lines.append(f"static const float helix_{mat}_scale[HELIX_LAYERS] = {{{vals}}};")
        lines.append("")

    if meta["use_hadamard"]:
        lines.append("// Hadamard 对角缩放按层指针（float）")
        for mat in ("mix_x", "mix_z", "out_mix"):
            vals = ", ".join(f"helix_{mat}_d_l{l % NWB}" for l in range(L))
            lines.append(f"static const float* const helix_{mat}_d[HELIX_LAYERS] = {{{vals}}};")
        lines.append("")

    if meta["use_engram"]:
        lines.append("// Engram 每 slot 的量化 scale")
        lines.append(_float_array_1d("helix_engram_scale", scales["engram.table"]))
        lines.append("")

    if meta["early_layers"]:
        lines.append("// EarlyRise 早退头指针、scale 与层索引（0-based）")
        vals = ", ".join(f"helix_early_head_l{l}" for l in meta["early_layers"])
        lines.append(f"static const int8_t* const helix_early_head_w[HELIX_EARLY_EXITS] = {{{vals}}};")
        vals = ", ".join(_c_float(scales[f"early_heads.{l}.weight"])
                         for l in meta["early_layers"])
        lines.append(f"static const float helix_early_head_scale[HELIX_EARLY_EXITS] = {{{vals}}};")
        vals = ", ".join(str(int(l) - 1) for l in meta["early_layers"])
        lines.append(f"static const uint16_t helix_early_layer[HELIX_EARLY_EXITS] = {{{vals}}};")
        lines.append("")

    if meta["use_memory"]:
        lines.append("// Memory 按层指针与 scale（INT8 per-tensor）")
        for mat in ("mem_q", "mem_sk", "mem_sv", "mem_dk", "mem_dv"):
            if mat in ("mem_sk", "mem_sv") and not meta["mem_static"]:
                continue
            rel = {"mem_q": "memory.q_proj.weight", "mem_sk": "memory.static_k",
                   "mem_sv": "memory.static_v", "mem_dk": "memory.dyn_k.weight",
                   "mem_dv": "memory.dyn_v.weight"}[mat]
            vals = ", ".join(f"helix_{mat}_l{l % NWB}" for l in range(L))
            lines.append(f"static const int8_t* const helix_{mat}_w[HELIX_LAYERS] = {{{vals}}};")
            vals = ", ".join(_c_float(scales[f"layers.{l % NWB}.{rel}"]) for l in range(L))
            lines.append(f"static const float helix_{mat}_scale[HELIX_LAYERS] = {{{vals}}};")
        lines.append("")

    if meta["use_neuromod"]:
        lines.append("// Neuromod 按层指针（float）")
        for mat in ("nd_gain", "nd_bias"):
            vals = ", ".join(f"helix_{mat}_l{l % NWB}" for l in range(L))
            lines.append(f"static const float* const helix_{mat}[HELIX_LAYERS] = {{{vals}}};")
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
