"""Helix SSM 融合算子：编译 + 数值正确性 + benchmark（CPU）。

用法（WSL）：
    /opt/rocm-env/bin/python bench_ssm.py

对比对象：
  1. 融合算子（csrc/ssm_fused.cpp，串行递归，状态 O(B·D·N)）
  2. 逐算子并行实现（复刻 nucleus/helix.py HelixSSM.forward 的数学，
     材料化 [B,T,D,N] 中间张量）

输出：数值一致性 + 各实现的耗时与峰值中间张量内存。
"""
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csrc", "ssm_fused.cpp")

# ---- 编译融合算子（CPU） ----
ssm_ext = load(
    name="ssm_fused",
    sources=[SRC],
    extra_cflags=["-O3", "-fopenmp"],
    extra_ldflags=["-fopenmp"],
    verbose=False,
)


def ssm_ref(x, Bv, Cv, dt, a, Dv):
    """逐算子并行实现（复刻 helix.py 的 log-space 前缀和），用作 golden。"""
    logA = dt * a                                   # [B,T,D] 负值
    cumlog = torch.cumsum(logA, dim=1)              # [B,T,D]
    safe = torch.exp(cumlog.clamp(min=-80))         # P_t（±80 修复版，覆盖 float32 exp 边界）
    inv = torch.exp((-cumlog).clamp(max=80))        # 1/P_t
    B_bar = dt.unsqueeze(-1) * Bv.unsqueeze(2)      # [B,T,D,N]
    bx = B_bar * x.unsqueeze(-1)                    # [B,T,D,N]
    S = torch.cumsum(bx * inv.unsqueeze(-1), dim=1) # [B,T,D,N]
    h = safe.unsqueeze(-1) * S                      # [B,T,D,N]
    return torch.einsum("btn,btdn->btd", Cv, h) + Dv * x


def ssm_truth(x, Bv, Cv, dt, a, Dv):
    """float64 串行递归 ground truth（逐 t 循环，B/D/N 向量化）。"""
    B_, T, D = x.shape
    N = Bv.shape[-1]
    x = x.double(); Bv = Bv.double(); Cv = Cv.double()
    dt = dt.double(); a = a.double(); Dv = Dv.double()
    y = torch.zeros(B_, T, D, dtype=torch.float64)
    h = torch.zeros(B_, D, N, dtype=torch.float64)
    for t in range(T):
        A_bar = torch.exp(dt[:, t] * a)                       # [B,D]
        h = A_bar.unsqueeze(-1) * h \
            + (dt[:, t].unsqueeze(-1) * Bv[:, t].unsqueeze(1)) * x[:, t].unsqueeze(-1)
        y[:, t] = (Cv[:, t].unsqueeze(1) * h).sum(-1) + Dv * x[:, t]
    return y.float()


def ssm_chunked(x, Bv, Cv, dt, a, Dv, chunk=16):
    """分块 scan：块内 log-space 前缀和 + 块间递归，数值稳定（支持任意长 T）。

    块内只累积 chunk 步（cumlog 有界），块间递归用 exp 直接乘（下溢到 0 是正确
    行为），因此不像全局 log-space 前缀和那样依赖 clamp 硬截断。
    """
    B, T, D = x.shape
    N = Bv.shape[-1]
    L = chunk
    C = (T + L - 1) // L
    pad = C * L - T
    if pad > 0:
        x = F.pad(x, (0, 0, 0, pad))
        Bv = F.pad(Bv, (0, 0, 0, pad))
        Cv = F.pad(Cv, (0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
    Tp = C * L

    logA = dt * a                                            # [B,Tp,D]
    u = dt * x                                               # [B,Tp,D]
    logA = logA.view(B, C, L, D)
    u = u.view(B, C, L, D)
    Bv = Bv.view(B, C, L, N)
    Cv = Cv.view(B, C, L, N)
    xb = x.view(B, C, L, D)

    # 块内 log-space 前缀和（相对块起点）
    cum_in = torch.cumsum(logA, dim=2)                       # [B,C,L,D]
    safe_in = torch.exp(cum_in.clamp(min=-80))               # [B,C,L,D]
    inv_in = torch.exp((-cum_in).clamp(max=80))              # [B,C,L,D]

    # 块内局部状态（相对块起点 0）
    bx = u.unsqueeze(-1) * Bv.unsqueeze(3)                   # [B,C,L,D,N]
    S_in = torch.cumsum(bx * inv_in.unsqueeze(-1), dim=2)    # [B,C,L,D,N]
    h_local = safe_in.unsqueeze(-1) * S_in                   # [B,C,L,D,N]

    # 块间转移：块 c 起点状态 H_c（块间递归，C 步）
    A_chunk = torch.exp(cum_in[:, :, -1, :])                 # [B,C,D] 每块总衰减
    h_end = h_local[:, :, -1, :, :]                          # [B,C,D,N] 每块终点状态
    h_cur = torch.zeros(B, D, N, device=x.device, dtype=x.dtype)
    H_list = [h_cur]
    for c in range(C):
        h_cur = A_chunk[:, c].unsqueeze(-1) * h_cur + h_end[:, c]
        H_list.append(h_cur)
    H = torch.stack(H_list[:-1], dim=1)                      # [B,C,D,N]

    # 全局状态 = 块内局部 + 起点状态衰减贡献
    h = h_local + H.unsqueeze(2) * safe_in.unsqueeze(-1)     # [B,C,L,D,N]

    y = torch.einsum("bcln,bcldn->bcld", Cv, h) + Dv * xb    # [B,C,L,D]
    return y.reshape(B, Tp, D)[:, :T, :]


def run_case(B, T, D, N, seed=0, iters=50):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, D, generator=g)
    Bv = torch.randn(B, T, N, generator=g)
    Cv = torch.randn(B, T, N, generator=g)
    dt = torch.rand(B, T, D, generator=g) + 0.05          # 恒正
    a = -torch.rand(D, generator=g) * 0.5 - 0.01          # 负标量
    Dv = torch.ones(D)

    # 数值正确性
    y_ref = ssm_ref(x, Bv, Cv, dt, a, Dv)
    y_fused = ssm_ext.fwd(x, Bv, Cv, dt, a, Dv)
    diff = (y_ref - y_fused).abs()
    print(f"\n=== B={B} T={T} D={D} N={N} ===")
    print(f"  max abs diff : {diff.max().item():.3e}")
    print(f"  mean abs diff: {diff.mean().item():.3e}")
    print(f"  allclose(1e-3): {torch.allclose(y_ref, y_fused, rtol=1e-3, atol=1e-4)}")
    y_truth = ssm_truth(x, Bv, Cv, dt, a, Dv)
    print(f"  ref   vs truth: {(y_ref - y_truth).abs().max().item():.3e}")
    print(f"  fused vs truth: {(y_fused - y_truth).abs().max().item():.3e}")

    # benchmark 逐算子
    for _ in range(5):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
    t0 = time.perf_counter()
    for _ in range(iters):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
    t_ref = (time.perf_counter() - t0) / iters

    # benchmark 融合算子
    for _ in range(5):
        ssm_ext.fwd(x, Bv, Cv, dt, a, Dv)
    t0 = time.perf_counter()
    for _ in range(iters):
        ssm_ext.fwd(x, Bv, Cv, dt, a, Dv)
    t_fused = (time.perf_counter() - t0) / iters

    print(f"  ref   (逐算子): {t_ref * 1e3:8.3f} ms")
    print(f"  fused (融合)  : {t_fused * 1e3:8.3f} ms")
    print(f"  加速比        : {t_ref / t_fused:8.2f}x")

    # 峰值中间张量内存（float32 元素数）
    ref_peak = 3 * B * T * D * N          # B_bar + bx + S 三个 [B,T,D,N]
    fused_peak = B * D * N                 # 状态 h
    print(f"  峰值中间张量: ref={ref_peak * 4 / 1024:.1f} KB  fused={fused_peak * 4 / 1024:.1f} KB  "
          f"省 {ref_peak / max(fused_peak, 1):.0f}x")


def run_gpu_bench(B, T, D, N, seed=0, iters=100):
    if not torch.cuda.is_available():
        print("\n[GPU] 不可用，跳过")
        return
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(B, T, D, generator=g, device=dev)
    Bv = torch.randn(B, T, N, generator=g, device=dev)
    Cv = torch.randn(B, T, N, generator=g, device=dev)
    dt = torch.rand(B, T, D, generator=g, device=dev) + 0.05
    a = -torch.rand(D, generator=g, device=dev) * 0.5 - 0.01
    Dv = torch.ones(D, device=dev)

    # 正确性：GPU 逐算子（±80 修复版） vs CPU float64 truth
    y_ref_gpu = ssm_ref(x, Bv, Cv, dt, a, Dv)
    y_truth = ssm_truth(x.cpu(), Bv.cpu(), Cv.cpu(), dt.cpu(), a.cpu(), Dv.cpu())
    print(f"\n=== GPU {torch.cuda.get_device_name(0)} | B={B} T={T} D={D} N={N} ===")
    print(f"  ref(GPU ±80) vs truth: {(y_ref_gpu.cpu() - y_truth).abs().max().item():.3e}")

    # GPU 耗时
    torch.cuda.synchronize()
    for _ in range(10):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
    torch.cuda.synchronize()
    t_gpu = (time.perf_counter() - t0) / iters
    print(f"  ref(GPU 逐算子): {t_gpu * 1e3:.3f} ms")
    # 显存：材料化 3 个 [B,T,D,N] float32 中间张量
    print(f"  显存中间张量: {3 * B * T * D * N * 4 / 1024 / 1024:.1f} MB")


def run_long_case(B, T, D, N, chunk=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, D, generator=g)
    Bv = torch.randn(B, T, N, generator=g)
    Cv = torch.randn(B, T, N, generator=g)
    dt = torch.rand(B, T, D, generator=g) + 0.05
    a = -torch.rand(D, generator=g) * 0.5 - 0.01
    Dv = torch.ones(D)

    y_truth = ssm_truth(x, Bv, Cv, dt, a, Dv)
    y_chunked = ssm_chunked(x, Bv, Cv, dt, a, Dv, chunk=chunk)
    y_ref = ssm_ref(x, Bv, Cv, dt, a, Dv)   # 扩 clamp ±80
    print(f"\n=== 长序列 B={B} T={T} D={D} N={N} chunk={chunk} ===")
    print(f"  chunked vs truth : {(y_chunked - y_truth).abs().max().item():.3e}")
    print(f"  ref(±80) vs truth: {(y_ref - y_truth).abs().max().item():.3e}")


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()}")
    run_case(B=32, T=32, D=128, N=16)   # 训练典型：max_seq=32
    run_case(B=32, T=64, D=128, N=16)   # 长上下文：max_seq=64
    run_case(B=64, T=128, D=128, N=16)  # 更大 batch + 长序列
    run_gpu_bench(B=64, T=128, D=128, N=16)   # GPU 验证 + benchmark
    run_long_case(B=16, T=256, D=128, N=16)   # 分块 scan 长序列验证
    run_long_case(B=8, T=512, D=128, N=16)    # 超长序列（扩 clamp 应失败处）
