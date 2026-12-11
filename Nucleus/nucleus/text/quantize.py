"""INT8（per-tensor）/ INT4（per-channel）对称量化工具（Nucleus 内置，摆脱外部依赖）。"""
import numpy as np


def quantize_tensor(tensor, bits=8):
    """对称逐张量（per-tensor）量化，返回 (int8 数组, scale)。

    仅 bits=8 可靠。bits=4 的 per-tensor 精度不足（量化等级仅 15 级、
    整矩阵共用同一 scale，对有离群值的权重误差过大），请改用 quantize_int4。
    """
    tensor = np.asarray(tensor, dtype=np.float32)
    max_val = float(np.max(np.abs(tensor)))
    qmax = (1 << (bits - 1)) - 1          # int8 -> 127
    scale = max_val / qmax if max_val > 0 else 1.0
    q = np.clip(np.round(tensor / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def quantize_int4(tensor):
    """per-channel（每输出行一个 scale）对称 INT4 量化。

    tensor: [out, in] -> (打包 uint8 [out, ceil(in/2)], scale [out])。

    打包：每字节 2 个 int4，低 4 位在前、高 4 位在后；
    有符号值 q∈[-7,7] 编码为无符号 nibble = q + 8（范围 1..15），
    0 仅用于奇数列时末尾补齐（解码端按真实列数忽略）。
    """
    t = np.asarray(tensor, dtype=np.float32)
    qmax = 7
    max_abs = np.max(np.abs(t), axis=1)                        # [out]
    scale = np.where(max_abs > 0, max_abs / qmax, 1.0).astype(np.float32)
    q = np.clip(np.round(t / scale[:, None]), -qmax, qmax).astype(np.int32)
    out, in_ = q.shape
    flat = q.reshape(out, -1)
    if flat.shape[1] % 2:
        flat = np.pad(flat, ((0, 0), (0, 1)))
    lo = (flat[:, 0::2] + 8) & 0x0F
    hi = (flat[:, 1::2] + 8) & 0x0F
    packed = (lo | (hi << 4)).astype(np.uint8)
    return packed, scale
