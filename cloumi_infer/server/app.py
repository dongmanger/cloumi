"""OpenAI 兼容推理服务（FastAPI）。

接口：
    GET  /healthz
    GET  /metrics               进程内指标（按模型分桶，JSON）
    GET  /v1/models
    POST /v1/chat/completions   支持 stream=true（SSE）
    GET  /                      内置 Web 调试台

并发语义（显式，不做隐式串行）：
    - 单进程 CPU 推理，所有生成由一把全局锁串行执行；
    - 除正在执行的 1 个请求外，最多再排队 max_queue 个，超出立即返回 429；
    - 可选按模型配额（--model-quota NAME=N），每模型独立计数，超限 429；
    - 流式请求占用队列位直到生成结束或客户端断开（断开后 worker 尽快停止）。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..engine import GenerationResult
from ..metrics import Metrics
from ..registry import load_model
from ..router import ReplicaPool, build_replicas
from ..sampling import SamplingConfig
from .rag_flow import RagFlow, extract_prompt, ground_answer

_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "static", "index.html")


# ---------------------------------------------------------------- 模型注册

@dataclass
class ModelEntry:
    name: str
    engine: ReplicaPool
    ckpt: str
    params: int


def load_entries(specs: list, device: str = "cpu",
                 draft_specs: Optional[dict] = None,
                 draft_slots: Optional[int] = None,
                 prefix_cache_size: Optional[int] = None,
                 replicas: int = 1, route_tokens: int = 64) -> dict:
    """specs: [(name, path)] -> {name: ModelEntry}

    draft_specs: {name: draft_path}，为指定模型挂 SilentDash 草稿；
    draft_slots: 无草稿权重时用随机草稿（仅通路验证）；
    prefix_cache_size: SSM 状态快照前缀缓存条目数（None 默认 16，0 关闭）；
    replicas / route_tokens: 同机副本数与前缀 hash 路由长度。
    """
    entries = {}
    draft_specs = draft_specs or {}
    for name, path in specs:
        t0 = time.time()
        loaded = load_model(path, device=device)
        n_params = sum(p.numel() for p in loaded.model.parameters())
        draft = None
        draft_path = draft_specs.get(name)
        if draft_path or draft_slots:
            import torch

            from ..helix import EngramDraft

            state = None
            slots = int(draft_slots or 2048)
            if draft_path:
                payload = torch.load(draft_path, map_location="cpu", weights_only=False)
                state = (payload.get("state_dict", payload)
                         if isinstance(payload, dict) else payload)
                table = state.get("table") if isinstance(state, dict) else None
                if table is None:
                    raise ValueError(f"草稿权重缺少 table 字段: {draft_path}")
                slots, vs = int(table.shape[0]), int(table.shape[1])
                if vs != loaded.vocab_size:
                    raise ValueError(
                        f"草稿词表 {vs} 与模型 {loaded.vocab_size} 不一致: {draft_path}")
            draft = EngramDraft(loaded.vocab_size, n_slots=slots)
            if state is not None:
                draft.load_state_dict(state)
            draft = draft.to(device)
            print(f"[load] {name} 草稿 slots={slots}"
                  f"{'（随机初始化）' if state is None else ''}", flush=True)
        entries[name] = ModelEntry(
            name=name,
            engine=build_replicas(
                loaded.model, loaded.vocab, device=device,
                vocab_size=loaded.vocab_size, draft=draft,
                prefix_cache_size=prefix_cache_size,
                replicas=replicas, route_tokens=route_tokens),
            ckpt=os.path.basename(str(path)),
            params=n_params,
        )
        print(f"[load] {name} params={n_params:,} "
              f"vocab={loaded.vocab_size} replicas={replicas} "
              f"in {time.time() - t0:.1f}s", flush=True)
    return entries


# ---------------------------------------------------------------- 并发闸门

class Gate:
    """1 个执行位 + max_queue 个排队位，超限拒绝。"""

    def __init__(self, max_queue: int = 8):
        self.max_queue = max(0, int(max_queue))
        self._slots = threading.BoundedSemaphore(self.max_queue + 1)
        self.lock = threading.Lock()

    def try_enter(self) -> bool:
        return self._slots.acquire(blocking=False)

    def leave(self) -> None:
        self._slots.release()


class Quota:
    """按模型限制「执行中 + 排队中」的请求数；未配置或 <=0 表示不限制。

    与全局 Gate 并存：Gate 控整个进程的总排队，Quota 控单模型占用，
    避免一个模型（例如超长上下文）把全局闸门全部吃满。
    """

    def __init__(self, limits: Optional[dict] = None):
        self.limits = {}
        for name, value in (limits or {}).items():
            n = int(value)
            if n > 0:
                self.limits[str(name)] = n
        self._slots = {name: threading.BoundedSemaphore(n)
                       for name, n in self.limits.items()}

    def limit(self, model: str) -> int:
        return self.limits.get(str(model), 0)

    def try_enter(self, model: str) -> bool:
        sem = self._slots.get(str(model))
        return True if sem is None else sem.acquire(blocking=False)

    def leave(self, model: str) -> None:
        sem = self._slots.get(str(model))
        if sem is not None:
            sem.release()


# ---------------------------------------------------------------- 参数

def _num(body: dict, key: str, default: float) -> float:
    v = body.get(key)
    return default if v is None else float(v)


def _structured_from_body(body: dict):
    """OpenAI 风格 response_format + 原生 structured 字段 -> 约束规格。"""
    if body.get("structured") is not None:
        return body["structured"]
    rf = body.get("response_format")
    if not isinstance(rf, dict):
        return None
    kind = str(rf.get("type") or "")
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        spec = rf.get("json_schema") or {}
        if isinstance(spec, dict) and "schema" in spec:
            return {"type": "json_schema", "schema": spec["schema"]}
        return {"type": "json_schema", "schema": spec}
    return None


def build_cfg(body: dict, has_context: bool = False) -> SamplingConfig:
    """把 OpenAI 风格请求体映射到统一采样配置。"""
    temperature = _num(body, "temperature", 0.3)
    max_tokens = int(body.get("max_tokens") or 128)
    rep = body.get("repetition_penalty")
    if rep is None:
        rep = body.get("rep_penalty")
    allowed = body.get("allowed_ids")
    return SamplingConfig(
        temperature=temperature,
        top_k=int(body.get("top_k") or 0),
        min_p=_num(body, "min_p", 0.05),
        rep_penalty=1.5 if rep is None else float(rep),
        ban_leading_punct=bool(body.get("ban_leading_punct", True)),
        # RAG 这类分布外输入下首 token 常直接选 EOS（空回答），必须摘掉 EOS
        min_gen=8 if has_context else int(body.get("min_gen") or 0),
        force_prefix=str(body.get("force_prefix") or ""),
        max_tokens=max(1, min(max_tokens, 512)),
        seed=body.get("seed"),
        decode_mode=str(body.get("decode_mode") or "standard"),
        gamma=int(body.get("gamma") or 4),
        early_threshold=_num(body, "early_threshold", 0.9),
        # 约束解码白名单（Kernifer 协议层）：None = 不约束
        allowed_ids=(None if allowed is None else [int(t) for t in allowed]),
        # 结构化输出：response_format / structured 二选一
        structured=_structured_from_body(body),
        seq_seed=body.get("seq_seed"),
        deterministic=bool(body.get("deterministic", False)),
    )


def _usage(r: GenerationResult) -> dict:
    return {
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "total_tokens": r.prompt_tokens + r.completion_tokens,
    }


def _finish_reason(r: GenerationResult, cfg: SamplingConfig) -> str:
    # 调度器的终止原因优先（preempted/cancelled 都按长度截断上报）
    if r.finish_reason in ("length", "preempted", "cancelled"):
        return "length"
    return "length" if r.completion_tokens >= cfg.max_tokens else "stop"


def _chunk(rid, created, model, delta, finish=None, usage=None) -> str:
    obj = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        obj["usage"] = usage
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


class BatchRunner:
    """连续批处理执行器：后台线程把短窗口内的请求聚成一批，一次前向推进。

    同批必须是同一个 engine（cache 结构一致才能拼 batch）；不同模型的请求
    放回队列等下一批，不会被静默拼成一批。
    """

    def __init__(self, max_batch: int = 8, max_seq: int = 2048,
                 window_ms: float = 5.0):
        self.max_batch = max(1, int(max_batch))
        self.max_seq = max(1, int(max_seq))
        self.window_s = max(0.0, float(window_ms) / 1000.0)
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.stats = {"batches": 0, "requests": 0, "max_batch": 0}

    def submit(self, entry: "ModelEntry", prompt: str, cfg: SamplingConfig,
               debug: bool = False) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put((entry, prompt, cfg, debug, fut))
        return fut

    def _loop(self) -> None:
        while True:
            group = [self._q.get()]
            deferred = []
            deadline = time.perf_counter() + self.window_s
            while len(group) < self.max_batch:
                timeout = deadline - time.perf_counter()
                if timeout <= 0:
                    break
                try:
                    item = self._q.get(timeout=timeout)
                except queue.Empty:
                    break
                if item[0] is group[0][0]:
                    group.append(item)
                else:
                    deferred.append(item)
            for item in deferred:
                self._q.put(item)
            entry = group[0][0]
            try:
                results = entry.engine.generate_batch(
                    [g[1] for g in group], [g[2] for g in group],
                    max_batch=len(group), max_seq=self.max_seq,
                    return_steps=any(g[3] for g in group))
                for g, r in zip(group, results):
                    g[4].set_result(r)
                self.stats["batches"] += 1
                self.stats["requests"] += len(group)
                self.stats["max_batch"] = max(self.stats["max_batch"],
                                              len(group))
            except BaseException as e:  # noqa: BLE001 - 必须送回请求线程
                for g in group:
                    g[4].set_exception(e)


# ---------------------------------------------------------------- 应用

def create_app(entries: dict, gate: Optional[Gate] = None,
               rag: Optional[RagFlow] = None, max_batch: int = 1,
               max_seq: int = 2048, batch_mode: str = "serial",
               quotas: Optional[dict] = None) -> FastAPI:
    app = FastAPI(title="CloumiInfer", version="0.1.0")
    gate = gate or Gate()
    quota = Quota(quotas)
    metrics = Metrics()
    for name in entries:
        metrics.ensure(name)
    # 供测试/运维直接查看，避免再包一层
    app.state.metrics = metrics
    app.state.quota = quota
    default_model = next(iter(entries), None)
    batch_mode = str(batch_mode or "serial").lower()
    if batch_mode not in ("serial", "batched"):
        raise ValueError(f"batch_mode 只能是 serial / batched，收到 {batch_mode}")
    # 只有显式开启 batched 才启后台批处理线程；默认 serial 行为完全不变
    runner = (BatchRunner(max_batch=max_batch, max_seq=max_seq)
              if batch_mode == "batched" else None)

    def pick(name):
        if name and name in entries:
            return entries[name]
        return entries.get(default_model) if default_model else None

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok" if entries else "empty",
            "max_queue": gate.max_queue,
            "batch": {
                "mode": batch_mode,
                "max_batch": runner.max_batch if runner else 1,
                "stats": dict(runner.stats) if runner else {},
            },
            "models": [
                {"id": k, "params": v.params, "ckpt": v.ckpt,
                 "replicas": len(getattr(v.engine, "engines", [v.engine])),
                 "quota": quota.limit(k),
                 "prefix_cache": (v.engine.prefix_cache.stats()
                                  if getattr(v.engine, "prefix_cache", None)
                                  else {})}
                for k, v in entries.items()
            ],
        }

    @app.get("/metrics")
    def metrics_view():
        snap = metrics.snapshot()
        for name, entry in entries.items():
            d = snap["models"].setdefault(name, {})
            d["replicas"] = len(getattr(entry.engine, "engines", [entry.engine]))
            d["quota"] = quota.limit(name)
            d["prefix_cache"] = (entry.engine.prefix_cache.stats()
                                 if getattr(entry.engine, "prefix_cache", None)
                                 else {})
            d["last_batch_stats"] = dict(
                getattr(entry.engine, "last_batch_stats", None) or {})
        snap["gate"] = {"max_queue": gate.max_queue,
                        "quotas": dict(quota.limits)}
        snap["batch"] = {"mode": batch_mode,
                         "stats": dict(runner.stats) if runner else {}}
        return snap

    @app.get("/v1/models")
    def list_models():
        now = int(time.time())
        return {
            "object": "list",
            "data": [{"id": k, "object": "model", "created": now,
                      "owned_by": "cloumi"} for k in entries],
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        if os.path.isfile(_STATIC):
            with open(_STATIC, encoding="utf-8") as f:
                return HTMLResponse(f.read())
        return HTMLResponse("<h1>CloumiInfer</h1><p>缺少 static/index.html</p>")

    def _prepare(body: dict):
        """返回 (entry, prompt, sentences, cfg) 或抛 ValueError。"""
        question = extract_prompt(body)
        if not question:
            raise ValueError("empty messages")
        entry = pick(body.get("model"))
        if entry is None:
            raise LookupError("no model loaded")
        prompt, sentences = (question, [])
        if rag is not None:
            prompt, sentences = rag.prepare(question, body)
        cfg = build_cfg(body, has_context=bool(sentences))
        if cfg.decode_mode == "silent-dash" and entry.engine.draft is None:
            raise ValueError("该模型未配置 SilentDash 草稿（serve --draft NAME=PATH）")
        if cfg.decode_mode == "early-rise" and not getattr(
                entry.engine.model, "early_exit_set", None):
            raise ValueError("该模型 checkpoint 不含 EarlyRise 早退头")
        return entry, prompt, sentences, cfg

    def _release(entry) -> None:
        """闸门位与模型配额必须成对释放（含异常/断开路径）。"""
        gate.leave()
        quota.leave(entry.name)

    # ---- 非流式 ----
    def _generate_sync(entry, prompt, cfg, debug: bool, t_enter: float):
        with gate.lock:
            try:
                metrics.wait(entry.name,
                             (time.perf_counter() - t_enter) * 1000.0)
                if debug:
                    r = entry.engine.generate(prompt, cfg, return_steps=True)
                else:
                    r = entry.engine.generate(prompt, cfg)
                metrics.finished(entry.name, r)
                return r
            except BaseException:
                metrics.error(entry.name)
                raise
            finally:
                _release(entry)

    async def _blocking(entry, prompt, cfg, debug, t_enter):
        return await run_in_threadpool(_generate_sync, entry, prompt, cfg,
                                       debug, t_enter)

    def _response(rid, created, model, text, r, cfg, debug, sentences):
        body = {
            "id": rid,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": _finish_reason(r, cfg),
            }],
            "usage": _usage(r),
        }
        if debug:
            body["cloumi_debug"] = {
                "ttft_ms": r.ttft_ms,
                "total_ms": r.total_ms,
                "tokens_per_s": r.tokens_per_s,
                "decode_mode": r.decode_mode,
                "decode_stats": r.decode_stats,
                "steps": r.steps,
                "context": sentences,
            }
        return body

    # ---- 流式 ----
    def _stream_worker(entry, prompt, cfg, out: queue.Queue,
                       cancel: threading.Event, t_enter: float):
        result = None
        try:
            with gate.lock:
                metrics.wait(entry.name,
                             (time.perf_counter() - t_enter) * 1000.0)
                for item in entry.engine.generate(prompt, cfg, stream=True):
                    if isinstance(item, dict) and "__result__" in item:
                        result = item["__result__"]
                    if cancel.is_set():
                        break
                    out.put(item)
            # 客户端提前断开时可能没拿到统计，仍记一次生成（按已知/0 计）
            metrics.finished(entry.name, result or GenerationResult(text=""),
                             stream=True)
        except BaseException as e:  # noqa: BLE001 - 必须把异常送回主线程
            metrics.error(entry.name)
            out.put({"__error__": f"{type(e).__name__}: {e}"})
        finally:
            out.put({"__done__": True})
            _release(entry)

    async def _sse(entry, prompt, cfg, rid, created, model, sentences,
                   t_enter):
        out: queue.Queue = queue.Queue()
        cancel = threading.Event()
        th = threading.Thread(target=_stream_worker,
                              args=(entry, prompt, cfg, out, cancel, t_enter),
                              daemon=True)
        th.start()
        loop = asyncio.get_running_loop()
        result = None
        pieces: list = []
        try:
            yield _chunk(rid, created, model, {"role": "assistant"})
            while True:
                item = await loop.run_in_executor(None, out.get)
                if "__done__" in item:
                    break
                if "__error__" in item:
                    yield _chunk(rid, created, model,
                                 {"content": f"\n[错误] {item['__error__']}"},
                                 finish="stop")
                    break
                if "__result__" in item:
                    result = item["__result__"]
                    continue
                pieces.append(item)
                # RAG 需要先拿到完整回答做事实校验，因此有资料时缓冲后再吐
                if not sentences:
                    yield _chunk(rid, created, model, {"content": item})
        finally:
            # 客户端断开时让 worker 尽快收尾；gate 由 worker 释放，避免双重释放
            cancel.set()
        if result is None:
            result = GenerationResult(text="")
        if sentences:
            text = ground_answer("".join(pieces), sentences)
            for i in range(0, len(text), 6):
                yield _chunk(rid, created, model, {"content": text[i:i + 6]})
        yield _chunk(rid, created, model, {}, finish=_finish_reason(result, cfg),
                     usage=_usage(result))
        yield "data: [DONE]\n\n"

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid json"}, status_code=400)

        try:
            entry, prompt, sentences, cfg = _prepare(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except LookupError as e:
            return JSONResponse({"error": str(e)}, status_code=503)

        metrics.request(entry.name)
        t_enter = time.perf_counter()
        if not quota.try_enter(entry.name):
            metrics.reject(entry.name, "quota")
            return JSONResponse(
                {"error": f"模型 {entry.name} 并发配额已满"
                          f"（上限 {quota.limit(entry.name)}），请稍后重试"},
                status_code=429)
        if not gate.try_enter():
            quota.leave(entry.name)
            metrics.reject(entry.name, "queue")
            return JSONResponse(
                {"error": f"服务繁忙（排队上限 {gate.max_queue}），请稍后重试"},
                status_code=429)

        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        debug = bool(body.get("debug"))
        stream = bool(body.get("stream"))

        if stream:
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            return StreamingResponse(
                _sse(entry, prompt, cfg, rid, created, entry.name, sentences,
                     t_enter),
                media_type="text/event-stream", headers=headers)

        # 批处理只接 standard 解码；silent-dash / early-rise 是单序列算法，
        # 显式回退到串行路径（流式亦然）。
        use_batch = runner is not None and cfg.decode_mode == "standard"
        if use_batch:
            try:
                metrics.wait(entry.name,
                             (time.perf_counter() - t_enter) * 1000.0)
                fut = runner.submit(entry, prompt, cfg, debug)
                r = await asyncio.wrap_future(fut)
                metrics.finished(entry.name, r)
            except Exception as e:
                metrics.error(entry.name)
                return JSONResponse({"error": f"{type(e).__name__}: {e}"},
                                    status_code=500)
            finally:
                _release(entry)
        else:
            try:
                r = await _blocking(entry, prompt, cfg, debug, t_enter)
            except Exception as e:  # 闸门已在 _generate_sync 释放
                return JSONResponse({"error": f"{type(e).__name__}: {e}"},
                                    status_code=500)
        if sentences:
            r.text = ground_answer(r.text, sentences)
        return _response(rid, created, entry.name, r.text, r, cfg, debug,
                         sentences)

    return app
