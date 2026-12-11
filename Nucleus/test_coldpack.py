"""验证 ColdPack（冷打包）：Disk 层专家低比特打包存盘，round-trip 误差受控且字节减半。

默认 disk_bits=0（不量化）的「分层不改数值」语义由 test_multitier.py 保证；
本测试验证显式开启 ColdPack 时的量化误差上界（≤ scale = max_abs/127）与磁盘
字节收益（int8 + scale 远小于 fp32 的一半）。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text.multitier import ExpertTierStore

torch.manual_seed(0)


def main():
    E, D, H = 8, 64, 128
    w1 = torch.randn(E, D, H)
    w2 = torch.randn(E, H, D)
    disk = tempfile.mkdtemp(prefix="nucleus_coldpack_")

    store = ExpertTierStore(w1, w2, vram_capacity=2, ram_capacity=2,
                            device="cpu", disk_dir=disk, disk_bits=8)
    cold = store.tiers()["disk"][0]
    assert cold is not None, "没有冷专家在 Disk 层"

    # round-trip：反序列化 + 反量化后误差 ≤ int8 的量化步长
    m1, m2 = store.materialize(cold, "cpu")
    err1 = (m1 - w1[cold]).abs().max().item()
    err2 = (m2 - w2[cold]).abs().max().item()
    bound1 = w1[cold].abs().max().item() / 127
    bound2 = w2[cold].abs().max().item() / 127
    print(f"ColdPack round-trip 误差: {err1:.3e} / {err2:.3e}"
          f"（上界 {bound1:.3e} / {bound2:.3e}）")
    assert err1 <= bound1 + 1e-6 and err2 <= bound2 + 1e-6

    # 字节收益：打包后 < fp32 一半
    path = os.path.join(disk, f"expert_{cold}.pt")
    fp32_bytes = w1[cold].numel() * 4 + w2[cold].numel() * 4
    packed = os.path.getsize(path)
    assert store.disk_bytes() > 0
    print(f"磁盘字节: fp32={fp32_bytes} -> packed={packed}（{packed / fp32_bytes:.0%}）")
    assert packed < fp32_bytes // 2
    print("ColdPack ✅")


if __name__ == "__main__":
    main()
