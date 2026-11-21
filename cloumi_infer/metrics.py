"""服务指标：进程内线程安全计数 + 按模型分桶的只读快照。

为什么不用 prometheus_client：单进程 CPU 推理服务只需要「够用且零依赖」，
``GET /metrics`` 直接吐 JSON 就能被采集器抓走；按模型分桶是为了多模型场景下
能看出是哪个模型在排队/被拒，而不是只有一堆全局计数。

计数语义（与请求生命周期一致）：
- ``requests_total``：通过参数校验、进入并发闸门的请求（含随后被拒的）；
- ``rejected_total``：429 拒绝，按原因拆成 ``rejected_queue`` / ``rejected_quota``；
- ``generations``：真正跑完并拿到 GenerationResult 的生成次数（流式断开也算）；
- ``queue_wait_ms``：从拿到闸门位到真正开始前向的等待时间（串行锁排队）。
"""

from __future__ import annotations

import threading
import time

_KEYS = (
    "requests_total", "rejected_total", "rejected_queue", "rejected_quota",
    "errors_total", "generations", "streams",
    "queue_wait_ms", "queue_waits", "ttft_ms", "latency_ms",
    "tokens_out_total", "tokens_prompt_total",
)


class Metrics:
    """按模型累加计数；所有写入串行化，读取走快照。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.started_at = time.time()
        self._models: dict = {}

    # ------------------------------------------------------------ 写入

    @staticmethod
    def _blank() -> dict:
        return {k: 0 for k in _KEYS}

    def _slot(self, model: str) -> dict:
        # 调用方需持有 self._lock
        return self._models.setdefault(str(model), self._blank())

    def ensure(self, model: str) -> None:
        """注册模型，保证 0 请求时 /metrics 也能看到该模型。"""
        with self._lock:
            self._slot(model)

    def request(self, model: str) -> None:
        with self._lock:
            self._slot(model)["requests_total"] += 1

    def reject(self, model: str, reason: str = "queue") -> None:
        key = "rejected_quota" if reason == "quota" else "rejected_queue"
        with self._lock:
            m = self._slot(model)
            m["rejected_total"] += 1
            m[key] += 1

    def error(self, model: str) -> None:
        with self._lock:
            self._slot(model)["errors_total"] += 1

    def wait(self, model: str, ms: float) -> None:
        with self._lock:
            m = self._slot(model)
            m["queue_wait_ms"] += max(0.0, float(ms))
            m["queue_waits"] += 1

    def finished(self, model: str, result, stream: bool = False) -> None:
        """result 需提供 ttft_ms/total_ms/completion_tokens/prompt_tokens。"""
        ttft = float(getattr(result, "ttft_ms", 0.0) or 0.0)
        latency = float(getattr(result, "total_ms", 0.0) or 0.0)
        out = int(getattr(result, "completion_tokens", 0) or 0)
        prompt = int(getattr(result, "prompt_tokens", 0) or 0)
        with self._lock:
            m = self._slot(model)
            m["generations"] += 1
            if stream:
                m["streams"] += 1
            m["ttft_ms"] += ttft
            m["latency_ms"] += latency
            m["tokens_out_total"] += out
            m["tokens_prompt_total"] += prompt

    # ------------------------------------------------------------ 读取

    @staticmethod
    def _render(raw: dict) -> dict:
        gens = raw["generations"] or 0
        waits = raw["queue_waits"] or 0
        latency = raw["latency_ms"]
        out = {k: (round(v, 2) if isinstance(v, float) else v)
               for k, v in raw.items()}
        out["queue_wait_ms_avg"] = round(raw["queue_wait_ms"] / waits, 2) if waits else 0.0
        out["ttft_ms_avg"] = round(raw["ttft_ms"] / gens, 2) if gens else 0.0
        out["latency_ms_avg"] = round(latency / gens, 2) if gens else 0.0
        out["tokens_per_s"] = (round(raw["tokens_out_total"] / (latency / 1000.0), 2)
                               if latency > 0 else 0.0)
        return out

    def snapshot(self) -> dict:
        with self._lock:
            models = {name: self._render(raw)
                      for name, raw in sorted(self._models.items())}
            raw_totals = {k: sum(raw[k] for raw in self._models.values())
                          for k in _KEYS}
            uptime = time.time() - self.started_at
        totals = self._render(raw_totals)
        return {
            "uptime_s": round(uptime, 1),
            "models": models,
            "totals": totals,
        }
