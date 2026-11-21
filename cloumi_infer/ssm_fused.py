"""Helix SSM 融合算子（torch autograd 封装）。

把 csrc/ssm_fused.cpp（CPU）与 csrc/ssm_gpu.hip（GPU）的串行递归
forward/backward 包成 torch.autograd.Function，让 HelixSSM 在训练/推理时
走融合算子：forward 不材料化 [B,T,D,N] 中间张量，backward 用“重算 h 序列 +
反向递归”实现 BPTT。数学与 helix.py 的 _ssm_chunked_scan 完全一致。

首次调用会 JIT 编译（之后走 torch 扩展缓存）。
"""
import os

from . import backend as B

_HERE = os.path.dirname(os.path.abspath(__file__))
# ssm_fused 现在位于 nucleus/text/ 下，csrc 在 nucleus 的上一级（Nucleus/csrc）
_CSRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "csrc")

_cpu_ext = None
_gpu_ext = None
_fn_cache = {}
_cuda_fastpath = None


def has_cuda_fastpath() -> bool:
    """GPU 融合算子是否可用（只探测，不触发 JIT 编译）。

    条件：CUDA 可用且 csrc/ssm_gpu.hip 存在。首次探测后缓存结果；
    不可用时 HelixSSM 回退到纯 torch 的分块 scan（数学等价）。
    """
    global _cuda_fastpath
    if _cuda_fastpath is None:
        try:
            _cuda_fastpath = bool(B.torch.cuda.is_available()
                                  and os.path.isfile(os.path.join(_CSRC, "ssm_gpu.hip")))
        except Exception:
            _cuda_fastpath = False
    return _cuda_fastpath


def _get_cpu_ext():
    global _cpu_ext
    if _cpu_ext is None:
        from torch.utils.cpp_extension import load
        _cpu_ext = load(
            name="ssm_fused",
            sources=[os.path.join(_CSRC, "ssm_fused.cpp")],
            extra_cflags=["-O3", "-fopenmp"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    return _cpu_ext


def _get_gpu_ext():
    global _gpu_ext
    if _gpu_ext is None:
        from torch.utils.cpp_extension import load
        # 不再硬编码 ROCm 路径 / 污染全局 PATH：hipcc 由 torch 依据 ROCM_HOME / PATH
        # 自动定位（ROCm 环境由用户在 shell 或 backend 中配置，版本可自由指定）。
        _gpu_ext = load(
            name="ssm_gpu",
            sources=[os.path.join(_CSRC, "ssm_gpu.hip")],
            extra_cflags=["--offload-arch=gfx1100", "-O3"],
            verbose=False,
        )
    return _gpu_ext


def _fn_for(ext):
    key = id(ext)
    if key not in _fn_cache:
        class _Fused(B.torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, Bv, Cv, dt, a, Dv):
                # 融合 kernel 假定行连续；HelixSSM 传入的 Bv/Cv 是 xz 的 slice 视图，
                # 必须 .contiguous() 后才能按 [B,T,N] 线性索引，否则前向直接错误。
                x = x.contiguous()
                Bv = Bv.contiguous()
                Cv = Cv.contiguous()
                dt = dt.contiguous()
                a = a.contiguous()
                Dv = Dv.contiguous()
                ctx.save_for_backward(x, Bv, Cv, dt, a, Dv)
                return ext.fwd(x, Bv, Cv, dt, a, Dv)

            @staticmethod
            def backward(ctx, grad_y):
                x, Bv, Cv, dt, a, Dv = ctx.saved_tensors
                grad_y = grad_y.contiguous()
                gx, gBv, gCv, gdt, ga, gDv = ext.bwd(grad_y, x, Bv, Cv, dt, a, Dv)
                return gx, gBv, gCv, gdt, ga, gDv

        _fn_cache[key] = _Fused
    return _fn_cache[key]


def ssm_fused(x, Bv, Cv, dt, a, Dv):
    """融合 SSM forward（自动按 x 所在设备选 CPU/GPU 实现）。"""
    ext = _get_gpu_ext() if x.is_cuda else _get_cpu_ext()
    return _fn_for(ext).apply(x, Bv, Cv, dt, a, Dv)
