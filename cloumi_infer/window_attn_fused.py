"""Helix 窗口注意力融合算子（torch autograd 封装）。

把 csrc/window_attn_gpu.hip 的 forward/backward 包成 torch.autograd.Function，
让 HelixBlock._window_attn 在训练/推理时可走融合路径：forward 不物化
[B,H,T,hd,W] 的 k_band/v_band（省 W 倍显存 + 消除 unfold 拷贝），backward 重算
scores/attn（recompute），dK/dV 用 atomicAdd 跨 query 累加。

数学与 helix.py 的 unfold 版严格一致。首次调用会 JIT 编译（走 torch 扩展缓存）。
"""
import os

from . import backend as B

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "csrc")

_gpu_ext = None
_fn = None
_cuda_fastpath = None


def has_cuda_fastpath() -> bool:
    """HIP 窗口注意力算子是否可用（只探测，不触发 JIT 编译）。

    条件：CUDA 可用且 csrc/window_attn_gpu.hip 存在。不可用时
    HelixBlock._window_attn 回退 unfold 版（数学等价）。
    """
    global _cuda_fastpath
    if _cuda_fastpath is None:
        try:
            _cuda_fastpath = bool(B.torch.cuda.is_available()
                                  and os.path.isfile(os.path.join(_CSRC, "window_attn_gpu.hip")))
        except Exception:
            _cuda_fastpath = False
    return _cuda_fastpath


def _get_ext():
    global _gpu_ext
    if _gpu_ext is None:
        from torch.utils.cpp_extension import load
        _gpu_ext = load(
            name="window_attn_gpu",
            sources=[os.path.join(_CSRC, "window_attn_gpu.hip")],
            extra_cflags=["--offload-arch=gfx1100", "-O3"],
            verbose=False,
        )
    return _gpu_ext


def _get_fn():
    global _fn
    if _fn is None:
        ext = _get_ext()

        class _Fused(B.torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, W, scale):
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
                ctx.save_for_backward(q, k, v)
                ctx.W = W
                ctx.scale = scale
                return ext.fwd(q, k, v, W, scale)

            @staticmethod
            def backward(ctx, grad_o):
                q, k, v = ctx.saved_tensors
                grad_o = grad_o.contiguous()
                gq, gk, gv = ext.bwd(grad_o, q, k, v, ctx.W, ctx.scale)
                return gq, gk, gv, None, None

        _fn = _Fused
    return _fn


def window_attn_fused(q, k, v, W, scale):
    """融合窗口注意力 forward（HIP）。q/k/v 各 [B,H,T,hd]，返回 [B,H,T,hd]。"""
    return _get_fn().apply(q, k, v, W, scale)
