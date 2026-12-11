"""编译并验证 Helix SSM GPU 融合算子（HIP / ROCm）。

用法（WSL）：
    /opt/rocm-env/bin/python build_gpu_ssm.py
"""
import os
os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
os.environ.setdefault("ROCM_HOME", "/opt/rocm-7.2.4")
# ninja 与 hipcc 所在目录（WSL 下不继承宿主 PATH）
os.environ["PATH"] = "/opt/rocm-env/bin:/opt/rocm-7.2.4/bin:" + os.environ.get("PATH", "")

import time
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csrc", "ssm_gpu.hip")

ssm_gpu = load(
    name="ssm_gpu",
    sources=[SRC],
    extra_cflags=["--offload-arch=gfx1100", "-O3"],
    verbose=True,
)


def ssm_ref(x, Bv, Cv, dt, a, Dv):
    """逐算子并行实现（材料化 [B,T,D,N] 中间张量），用作 GPU 对比基线。"""
    logA = dt * a
    cumlog = torch.cumsum(logA, dim=1)
    safe = torch.exp(cumlog.clamp(min=-80))
    inv = torch.exp((-cumlog).clamp(max=80))
    B_bar = dt.unsqueeze(-1) * Bv.unsqueeze(2)
    bx = B_bar * x.unsqueeze(-1)
    S = torch.cumsum(bx * inv.unsqueeze(-1), dim=1)
    h = safe.unsqueeze(-1) * S
    return torch.einsum("btn,btdn->btd", Cv, h) + Dv * x


def ssm_truth(x, Bv, Cv, dt, a, Dv):
    B_, T, D = x.shape
    N = Bv.shape[-1]
    x = x.double(); Bv = Bv.double(); Cv = Cv.double()
    dt = dt.double(); a = a.double(); Dv = Dv.double()
    y = torch.zeros(B_, T, D, dtype=torch.float64)
    h = torch.zeros(B_, D, N, dtype=torch.float64)
    for t in range(T):
        A_bar = torch.exp(dt[:, t] * a)
        h = A_bar.unsqueeze(-1) * h + (dt[:, t].unsqueeze(-1) * Bv[:, t].unsqueeze(1)) * x[:, t].unsqueeze(-1)
        y[:, t] = (Cv[:, t].unsqueeze(1) * h).sum(-1) + Dv * x[:, t]
    return y.float()


def run(B, T, D, N, seed=0, iters=200):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(B, T, D, generator=g, device=dev)
    Bv = torch.randn(B, T, N, generator=g, device=dev)
    Cv = torch.randn(B, T, N, generator=g, device=dev)
    dt = torch.rand(B, T, D, generator=g, device=dev) + 0.05
    a = -torch.rand(D, generator=g, device=dev) * 0.5 - 0.01
    Dv = torch.ones(D, device=dev)

    y_fused = ssm_gpu.fwd(x, Bv, Cv, dt, a, Dv)
    y_truth = ssm_truth(x.cpu(), Bv.cpu(), Cv.cpu(), dt.cpu(), a.cpu(), Dv.cpu())
    diff = (y_fused.cpu() - y_truth).abs()
    print(f"\n=== GPU {torch.cuda.get_device_name(0)} | B={B} T={T} D={D} N={N} ===")
    print(f"  fused vs truth: max {diff.max().item():.3e}  mean {diff.mean().item():.3e}")

    # benchmark：逐算子（GPU） vs 融合（GPU）
    for _ in range(10):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
        ssm_gpu.fwd(x, Bv, Cv, dt, a, Dv)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ssm_ref(x, Bv, Cv, dt, a, Dv)
    torch.cuda.synchronize()
    t_ref = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        ssm_gpu.fwd(x, Bv, Cv, dt, a, Dv)
    torch.cuda.synchronize()
    t_fused = (time.perf_counter() - t0) / iters

    ref_mem = 3 * B * T * D * N * 4 / 1024 / 1024   # 3 个 [B,T,D,N] float32
    fused_mem = B * D * N * 4 / 1024 / 1024          # 状态 h
    print(f"  逐算子(GPU): {t_ref * 1e3:7.3f} ms  中间显存 {ref_mem:6.1f} MB")
    print(f"  融合(GPU)  : {t_fused * 1e3:7.3f} ms  状态显存 {fused_mem * 1024:6.1f} KB")
    print(f"  加速 {t_ref / t_fused:6.1f}x   显存省 {ref_mem / max(fused_mem, 1e-9):6.0f}x")


if __name__ == "__main__":
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    run(B=32, T=32, D=128, N=16)
    run(B=64, T=128, D=128, N=16)
    run(B=64, T=256, D=128, N=16)
