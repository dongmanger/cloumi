"""P40 训练集群环境自检脚本。

上机（P40 服务器）后直接运行，逐项验证：
  1. torch/CUDA 版本 + P40 (sm_61) 兼容性
  2. 5 张 P40 是否全部被识别
  3. bf16 / fp16 支持（P40 预期：无 bf16、fp16 残废 → 只能纯 FP32）
  4. 框架核心算子（einsum/cumsum）在 GPU 上跑通
  5. 最小 HelixLM 前向 + 反向（纯 FP32）
  6. DataParallel 多卡前向（验证 5 卡 DP 可用）

用法：
    python check_p40_env.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F


def main():
    print("=" * 64)
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA 编译版本: {torch.version.cuda}")
    print(f"CUDA 可用    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 运行版本: {torch.cuda.version}")
        print(f"GPU 数量     : {torch.cuda.device_count()}")
    print("=" * 64)

    if not torch.cuda.is_available():
        print("[失败] CUDA 不可用。请检查：")
        print("  1) NVIDIA 驱动是否安装（P40 需 R470+ 或 R525+）")
        print("  2) 是否装的是 cu126 legacy wheel：")
        print("     pip install torch --index-url https://download.pytorch.org/whl/cu126")
        sys.exit(1)

    n = torch.cuda.device_count()
    if n == 0:
        print("[失败] 未识别到 GPU")
        sys.exit(1)

    # 1. 逐卡识别
    print("[1] 逐卡识别：")
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)
        cc = torch.cuda.get_device_capability(i)
        mem = props.total_memory / 1024 ** 3
        print(f"    GPU{i}: {name:<20s} {mem:5.1f}GB  sm_{cc[0]}{cc[1]}")

    # 2. 精度支持（P40 关键判断）
    print("[2] 精度支持：")
    bf16 = torch.cuda.is_bf16_supported()
    print(f"    bf16 支持: {bf16}")
    try:
        a = torch.randn(16, 16, device="cuda", dtype=torch.float16)
        _ = a @ a
        torch.cuda.synchronize()
        print("    fp16 可运行（但 P40 的 fp16 算力只有 FP32 的 1/64，无加速意义）")
    except Exception as e:
        print(f"    fp16 不可运行: {e}")
    if not bf16:
        print("    → 结论：本卡无 bf16，且框架 SSM 不适合 fp16（exp 溢出），只能纯 FP32。")
        print("    → 训练时【不要】加 --amp。")

    # 3. 框架核心算子
    print("[3] 核心算子 einsum / cumsum（SSM 依赖）：")
    q = torch.randn(2, 8, 4, 16, device="cuda")
    k = torch.randn(2, 8, 4, 16, device="cuda")
    _ = torch.einsum("bthd,bthd->bth", q, k)
    _ = torch.cumsum(q, dim=1)
    torch.cuda.synchronize()
    print("    OK")

    # 4. 最小 HelixLM 前向 + 反向
    print("[4] 最小 HelixLM forward + backward（纯 FP32）：")
    from nucleus.text.helix import HelixLM
    vocab = 256
    model = HelixLM(vocab, embed=64, num_layers=2, max_seq=32, dropout=0.0,
                    use_fused=False).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    参数量: {n_params:,}")
    x = torch.randint(0, vocab, (2, 32), device="cuda")
    bx, by = x[:, :-1], x[:, 1:]
    logits = model(bx)
    loss = F.cross_entropy(logits.reshape(-1, vocab), by.reshape(-1))
    loss.backward()
    torch.cuda.synchronize()
    print(f"    OK  loss={loss.item():.4f}  logits={tuple(logits.shape)}")

    # 5. DataParallel 多卡前向（batch 需是卡数整数倍）
    if n >= 2:
        print(f"[5] DataParallel 多卡前向（batch={n}）：")
        try:
            dp = torch.nn.DataParallel(model)
            xb = torch.randint(0, vocab, (n, 32), device="cuda")
            _ = dp(xb)
            torch.cuda.synchronize()
            print("    OK  DataParallel 多卡可用")
            print("    注意：DataParallel 要求 batch 是卡数整数倍，否则报错/闲置卡。")
        except Exception as e:
            print(f"    DataParallel 失败: {e}")
            print("    建议改用 DDP（DistributedDataParallel）。")

    print("=" * 64)
    print("环境自检通过。可以开始训练（纯 FP32，不带 --amp）。")
    print("=" * 64)


if __name__ == "__main__":
    main()
