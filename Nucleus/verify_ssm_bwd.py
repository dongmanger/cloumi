"""Helix SSM 融合算子 backward 数值验证（CPU + GPU）。

用法（WSL）：
    /opt/rocm-env/bin/python -u verify_ssm_bwd.py

验证方式：
  1. 融合算子 forward/backward（autograd.Function 包装）与
     nucleus/helix.py 的 _ssm_chunked_scan（纯 torch，autograd 自动求导）
     在随机输入下对拍 6 个输入的梯度。
  2. torch.autograd.gradcheck 独立验证解析梯度（float32，放宽容差）。
"""
import os
import sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# 环境变量需在 import torch 前设置（GPU 场景）
os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
os.environ.setdefault("ROCM_HOME", "/opt/rocm-7.2.4")
os.environ["PATH"] = "/opt/rocm-env/bin:/opt/rocm-7.2.4/bin:" + os.environ.get("PATH", "")

from torch.utils.cpp_extension import load
from nucleus.text.helix import _ssm_chunked_scan

# ---- 编译 ----
ssm_cpu = load(
    name="ssm_fused",
    sources=[os.path.join(HERE, "csrc", "ssm_fused.cpp")],
    extra_cflags=["-O3", "-fopenmp"],
    extra_ldflags=["-fopenmp"],
    verbose=False,
)

ssm_gpu = None
if torch.cuda.is_available():
    ssm_gpu = load(
        name="ssm_gpu",
        sources=[os.path.join(HERE, "csrc", "ssm_gpu.hip")],
        extra_cflags=["--offload-arch=gfx1100", "-O3"],
        verbose=False,
    )


def make_fused(ext):
    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, Bv, Cv, dt, a, Dv):
            ctx.save_for_backward(x, Bv, Cv, dt, a, Dv)
            return ext.fwd(x, Bv, Cv, dt, a, Dv)

        @staticmethod
        def backward(ctx, grad_y):
            x, Bv, Cv, dt, a, Dv = ctx.saved_tensors
            gx, gBv, gCv, gdt, ga, gDv = ext.bwd(grad_y, x, Bv, Cv, dt, a, Dv)
            return gx, gBv, gCv, gdt, ga, gDv

    return Fused


def gen(dev, B, T, D, N, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(B, T, D, generator=g, device=dev)
    Bv = torch.randn(B, T, N, generator=g, device=dev)
    Cv = torch.randn(B, T, N, generator=g, device=dev)
    dt = torch.rand(B, T, D, generator=g, device=dev) + 0.05
    a = -torch.rand(D, generator=g, device=dev) * 0.5 - 0.01
    Dv = torch.ones(D, device=dev)
    return x, Bv, Cv, dt, a, Dv


def compare(ext, dev, B, T, D, N, seed=0):
    Fused = make_fused(ext)
    x, Bv, Cv, dt, a, Dv = gen(dev, B, T, D, N, seed)
    w = torch.randn(B, T, D, device=dev)

    def leaves(vals):
        return [v.clone().requires_grad_() for v in vals]

    lf = leaves([x, Bv, Cv, dt, a, Dv])
    lr = leaves([x, Bv, Cv, dt, a, Dv])

    yf = Fused.apply(*lf)
    yr = _ssm_chunked_scan(*lr, chunk=16)
    if dev == "cuda":
        torch.cuda.synchronize()

    gf = torch.autograd.grad((yf * w).sum(), lf, allow_unused=True)
    gr = torch.autograd.grad((yr * w).sum(), lr, allow_unused=True)

    names = ["x", "Bv", "Cv", "dt", "a", "Dv"]
    print(f"\n=== {dev} | B={B} T={T} D={D} N={N} ===")
    ok = True
    for n, f, r in zip(names, gf, gr):
        d = (f - r).abs().max().item()
        scale = r.abs().max().item() + 1e-9
        rel = d / scale
        print(f"  grad {n:3s}: max abs diff {d:.3e}  rel {rel:.3e}")
        if rel > 1e-3:
            ok = False
    return ok


def gradcheck(ext, dev, B, T, D, N):
    Fused = make_fused(ext)
    x, Bv, Cv, dt, a, Dv = gen(dev, B, T, D, N, seed=7)
    inputs = [x.clone().requires_grad_(), Bv.clone().requires_grad_(),
              Cv.clone().requires_grad_(), dt.clone().requires_grad_(),
              a.clone().requires_grad_(), Dv.clone().requires_grad_()]
    ok = torch.autograd.gradcheck(Fused.apply, tuple(inputs), eps=1e-3,
                                  atol=1e-3, rtol=1e-2)
    print(f"  gradcheck({dev}): {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    # CPU
    compare(ssm_cpu, "cpu", B=2, T=16, D=32, N=8)
    compare(ssm_cpu, "cpu", B=4, T=32, D=64, N=16)
    # GPU
    if ssm_gpu is not None:
        compare(ssm_gpu, "cuda", B=2, T=16, D=32, N=8)
        compare(ssm_gpu, "cuda", B=4, T=32, D=64, N=16)
        gradcheck(ssm_gpu, "cuda", B=1, T=8, D=8, N=4)
