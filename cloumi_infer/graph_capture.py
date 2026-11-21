"""把单 token decode 捕获成 CUDA Graph（默认关闭，CLOUMI_GRAPH=1 开启）。

背景：单条 decode 每步只有 32 个左右 token 的矩阵向量乘，却要跑
``num_layers × (qkv + o + mlp + norm)`` 几十个 kernel，host 侧启动开销能占
一半以上。``torch.compile(mode="reduce-overhead")`` 在 KV cache 场景不可用：
KV 是每步原地写入的张量，inductor 判定 "mutated inputs" 后直接跳过 cudagraph。

这里改为手动捕获：配 ``enable_static_cache`` 已让 KV 形状与步数无关，把
``step_static`` 整段录成一张图，之后每步只做「写 token → replay」。
``pos_t`` 的自增也在图内，重放时自动生效。

限制（不满足时上层退回普通 eager 路径）：
- 仅 CUDA / ROCm 可用；
- 仅单序列（batch=1），且 KV 容量固定；
- 图绑定的是模型内那份静态 KV 缓存，换来新请求要复用同一份（enable_static_cache
  已按形状复用），只把位置归零。
"""

from __future__ import annotations

from typing import Optional

import torch


class StepGraph:
    """单 token step 的 CUDA Graph 包装器。"""

    def __init__(self, model, device="cuda", batch: int = 1,
                 capacity: int = 0, warmup: int = 3):
        if not capacity:
            raise ValueError("StepGraph 需要正的 capacity")
        self.model = model
        self.device = device
        self.batch = int(batch)
        self.capacity = int(capacity)
        caches = model.enable_static_cache(
            batch=self.batch, device=device, capacity=self.capacity)
        pos = caches[0]["pos_t"]
        # 捕获前的真实位置：warmup 与捕获各会真的执行一次 step，事后要还原
        saved = int(pos)
        self.tok = torch.zeros(self.batch, dtype=torch.long, device=device)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(max(1, int(warmup))):
                model.step_static(self.tok)
        torch.cuda.current_stream(device).wait_stream(stream)
        pos.fill_(saved)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = model.step_static(self.tok)
        # 捕获过程本身执行了一次，位置回退后才是可重复的起点
        pos.fill_(saved)
        torch.cuda.synchronize(device)

    def replay(self, token) -> torch.Tensor:
        """写入 token 并重放整图，返回固定地址的 logits（[batch, vocab]）。"""
        if isinstance(token, torch.Tensor):
            self.tok.copy_(token.view(-1).to(dtype=torch.long))
        else:
            self.tok.fill_(int(token))
        self.graph.replay()
        return self.logits


def get_step_graph(model, device="cuda", batch: int = 1, capacity: int = 0,
                   warmup: int = 3) -> Optional[StepGraph]:
    """按 (device, batch, capacity, dtype) 复用模型上的图，避免重复捕获。

    形状一致时复用同一份静态 KV 与同一张图；换了容量或精度会重新捕获。
    """
    cap = int(capacity)
    if not cap:
        return None
    try:
        dev_type = torch.device(device).type
    except (TypeError, RuntimeError):
        return None
    if dev_type != "cuda":
        return None
    dtype = next(model.parameters()).dtype
    key = (dev_type, int(batch), cap, str(dtype))
    cache = getattr(model, "_step_graph_cache", None)
    if cache is None:
        cache = {}
        model._step_graph_cache = cache
    hit = cache.get(key)
    if hit is not None:
        return hit
    graph = StepGraph(model, device=device, batch=batch, capacity=cap,
                      warmup=warmup)
    cache[key] = graph
    return graph


def graph_enabled() -> bool:
    """是否启用 CUDA Graph（CLOUMI_GRAPH=1/true/yes/on）。"""
    import os

    return os.environ.get("CLOUMI_GRAPH", "").strip().lower() in (
        "1", "true", "yes", "on")


__all__ = ["StepGraph", "get_step_graph", "graph_enabled"]
