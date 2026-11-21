"""torch.compile 可选加速开关（默认关闭）。

单 token decode 是典型的「小 kernel 多、调度开销占比高」负载，CUDA 上
``mode="reduce-overhead"``（CUDA Graph）能显著减少 host 侧开销；CPU 上编译
收益不稳定（动态 shape 易反复重编译），因此默认不启用。

用法：设置环境变量 ``CLOUMI_COMPILE=1`` 后创建 InferenceEngine，引擎会把
``model.step`` 换成编译版本；编译失败（torch 版本过旧、后端不可用）时打印
warning 并回退 eager，不影响正确性。
"""

from __future__ import annotations

import os
import warnings

# 与 torch.compile 的 mode 一一对应；只在显式开启时读取
_ENV_FLAG = "CLOUMI_COMPILE"


def compile_enabled() -> bool:
    """是否要求启用 torch.compile（CLOUMI_COMPILE=1/true/yes）。"""
    return os.environ.get(_ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on")


def maybe_compile(fn, mode: str = "reduce-overhead", dynamic: bool = False):
    """按需对 ``fn`` 做 torch.compile；未开启或失败时原样返回。

    失败回退用 ``warnings.warn`` 而不是静默吞掉，避免用户以为加速已生效。
    注意 torch.compile 是惰性的：真正的编译错误可能在首次调用时才抛出，
    这里只能捕获「拿到编译包装器」阶段的错误。
    """
    if not compile_enabled():
        return fn
    try:
        import torch

        compile_fn = getattr(torch, "compile", None)
        if compile_fn is None:
            warnings.warn("当前 torch 无 torch.compile，回退 eager 执行")
            return fn
        # torch.compile 是惰性的：真正的编译错误（如 Windows 上没有 C++ 编译器、
        # 遇到不支持的算子）在首次调用才抛出。打开 dynamo 的 suppress_errors，
        # 让首次调用自动回退 eager，避免推理直接崩溃。
        try:
            import torch._dynamo

            torch._dynamo.config.suppress_errors = True
        except Exception:
            pass
        return compile_fn(fn, mode=mode, dynamic=dynamic)
    except Exception as exc:  # 后端不可用 / 版本不支持
        warnings.warn(f"torch.compile 失败，回退 eager 执行：{exc}")
        return fn


__all__ = ["compile_enabled", "maybe_compile"]
