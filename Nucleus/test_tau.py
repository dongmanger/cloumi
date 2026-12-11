"""验证 τScope（韬镜）：字节核算与逐层计时可跑、数值合理。

覆盖三点：
1. 模型字节核算 == 参数量 × element_size；
2. 静态瓶颈判断：vocab 大的模型 out_head 主导，vocab 小的模型回到层堆栈；
3. 增量解码测 τ_token 与逐层计时正常产出（CPU 上快速验证）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text.helix import HelixLM
from nucleus.text.tau import (model_bytes, step_state_bytes, bottleneck,
                         enable_layer_timing, measure_tau_token)

torch.manual_seed(0)


def main():
    # 1) 字节核算
    m = HelixLM(128, 32, 3, 32, 0.0, d_state=8, window=8, n_heads=4).eval()
    parts = model_bytes(m)
    n_params = sum(p.numel() for p in m.parameters())
    assert sum(parts.values()) == n_params * 4, "字节核算与参数量不符"
    print(f"字节核算: out_head={parts['out_head']/1024:.1f}KiB "
          f"layers={parts['layers']/1024:.1f}KiB 总计 {n_params*4/1024:.1f}KiB ✅")

    # 2) 静态瓶颈：vocab 大 → out_head 主导；vocab 小 → 层堆栈
    big = HelixLM(4096, 32, 3, 32, 0.0, d_state=8, window=8, n_heads=4).eval()
    assert bottleneck(big)[0] == "out_head", f"大 vocab 应判 out_head，实际 {bottleneck(big)[0]}"
    small = HelixLM(64, 32, 3, 32, 0.0, d_state=8, window=8, n_heads=4).eval()
    assert bottleneck(small)[0] == "layers", f"小 vocab 应判 layers，实际 {bottleneck(small)[0]}"
    print(f"静态瓶颈判断: vocab=4096 -> [{bottleneck(big)[0]}]，vocab=64 -> [{bottleneck(small)[0]}] ✅")

    # 3) τ_token 测量 + 逐层计时
    enable_layer_timing(m)
    tau, times = measure_tau_token(m, [2, 5, 7, 9], warmup=2, samples=6)
    assert tau > 0 and len(times) == 6, f"τ 测量异常: tau={tau}, times={len(times)}"
    assert "layer1" in m.tau_timers and "out_head" in m.tau_timers
    print(f"τ_token 中位数 = {tau * 1000:.3f} ms（CPU, {len(times)} 样本）")
    print("逐层计时:", {k: f"{v * 1000:.3f}ms" for k, v in sorted(m.tau_timers.items())})
    print("τScope ✅")


if __name__ == "__main__":
    main()
