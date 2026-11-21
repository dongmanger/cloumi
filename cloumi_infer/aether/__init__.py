"""AetherFlow 图后端：把 CloumiInfer 的骨干「降级」成一张可移植的静态图。

为什么需要它
------------
CloumiInfer 原本只有 torch eager 一条执行路径。AetherFlow 是自研的语义 IR +
多后端执行框架（非自动微分），把前向写成图之后可以交给它的 CUDA / 优化 pass
去跑，也可以留在参考后端做逐位对拍。

定位
----
- **只读**依赖 aetherflow：本包不修改对方仓库一行代码；找不到时显式报错。
- **权重走图输入**，不用 ``constant(data=...)``：真实权重量级足以把 IR 撑爆，
  而且改成低比特后图还能复用。
- **形状全静态**：AetherFlow 的符号维只服务于训练期；推理期的 batch / 序列长度
  / cache 宽度都是构图期常量，所以按 ``(batch, seq, kv_len)`` 缓存图。
- 与 torch 路径共享同一份模型对象：权重只读，不做转换缓存以外的副作用。

对外只暴露 :class:`AetherCausalLM`（满足 ``model_base.CausalLM`` 契约），
其余是构图细节。
"""

from __future__ import annotations

import os
import sys

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))),
    "aetherflow",
)

_cached = None


def _candidates():
    """候选导入路径：显式环境变量优先，其次仓库同级目录。"""
    env = os.environ.get("CLOUMI_AETHERFLOW_PATH")
    if env:
        yield env
    yield _DEFAULT_PATH


def import_af():
    """导入 aetherflow，必要时把仓库同级目录注入 sys.path。

    不用 ``importlib.metadata``：aetherflow 目前是源码目录而非安装包，
    ``pip show`` 找不到它。用 ``hasattr(af, "Graph")`` 校验，避免把同名的
    无关模块当成后端。
    """
    global _cached
    if _cached is not None:
        return _cached

    errors = []
    try:
        import aetherflow as af
        if hasattr(af, "Graph"):
            _cached = af
            return af
        errors.append("已导入的 aetherflow 缺少 Graph：%s" % getattr(af, "__file__", "?"))
    except Exception as exc:
        errors.append("直接导入失败：%r" % (exc,))

    for path in _candidates():
        if not path or not os.path.isdir(path):
            continue
        added = path not in sys.path
        if added:
            sys.path.insert(0, path)
        try:
            import aetherflow as af
        except Exception as exc:
            errors.append("%s 导入失败：%r" % (path, exc))
            if added:
                sys.path.remove(path)
            continue
        if hasattr(af, "Graph"):
            _cached = af
            return af
        errors.append("%s 下缺少 Graph" % path)
        if added:
            sys.path.remove(path)

    raise ImportError(
        "未找到可用的 aetherflow（请把仓库放到 CloumiInfer 同级目录，"
        "或设置 CLOUMI_AETHERFLOW_PATH）。尝试记录：%s" % "；".join(errors)
    )


def available() -> bool:
    """aetherflow 是否可用（供 CLI / 测试做能力探测）。"""
    try:
        import_af()
        return True
    except ImportError:
        return False
