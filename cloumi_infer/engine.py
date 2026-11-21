"""推理引擎：cache 契约 + 预填充 + 增量生成（含流式）。

与 Nucleus 训练的数学契约保持一致：单 token 递推必须与全量前向逐 token 对齐。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import torch

from .compile_support import maybe_compile
from .decode import early_rise_stream, silent_dash_stream
from .model_base import prefill_logits
from .prefix_cache import SSMStateCache, clone_cache
from .sampling import EOS, PAD, SOS, Sampler, SamplingConfig
from .tokenizer import IncrementalDecoder


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tokens_per_s: float = 0.0
    steps: list = field(default_factory=list)
    decode_mode: str = "standard"
    decode_stats: dict = field(default_factory=dict)
    # stop / length / preempted / cancelled（批处理抢占时不留空回答）
    finish_reason: str = "stop"


class Session:
    """一次对话的状态：每层 SSM 状态 + 窗口 KV（由模型 create_cache 建立）。"""

    def __init__(self, model, device, batch: int = 1, step_fn=None,
                 capacity: Optional[int] = None, static_step_fn=None,
                 graph=None):
        self.model = model
        self.device = device
        self.batch = int(batch)
        # 可选：编译后的单 token step（torch.compile）；None 时直接用 model.step
        self.step_fn = step_fn
        self.static_step_fn = static_step_fn
        self.graph = graph
        self.static = False
        if capacity:
            enable = getattr(model, "enable_static_cache", None)
            if enable is None:
                raise ValueError(
                    f"{type(model).__name__} 不支持静态 KV 缓存"
                    f"（没有 enable_static_cache / capacity 接口）")
            # 静态缓存挂在模型上：图捕获时 KV 是模块内部状态，不会触发
            # inductor 的 "mutated inputs" 检查
            self.caches = enable(batch=self.batch, device=device,
                                 capacity=int(capacity))
            self.static = True
            self.capacity = int(capacity)
        else:
            self.caches = model.create_cache(batch=self.batch, device=device)
            self.capacity = None
        self.pos = 0

    def step(self, token) -> torch.Tensor:
        """token 为 int / [B] / [B,1]；返回 logits [B, vocab]。"""
        if isinstance(token, torch.Tensor):
            tok = token.to(dtype=torch.long, device=self.device)
        else:
            tok = torch.tensor([token], dtype=torch.long, device=self.device)
        if tok.dim() == 0:
            tok = tok.unsqueeze(0)
        if self.capacity is not None and self.pos + tok.shape[0] > self.capacity:
            raise ValueError(
                f"静态 KV 容量不足：已用 {self.pos} + 本次 {tok.shape[0]} "
                f"> capacity={self.capacity}")
        self.pos += tok.shape[0]
        if self.graph is not None:
            # 整步已被录进 CUDA Graph：写完 token 直接重放，KV/位置的自增
            # 都在图内完成
            return self.graph.replay(tok)
        if self.static:
            fn = self.static_step_fn or self.model.step_static
            return fn(tok)
        if self.step_fn is not None:
            return self.step_fn(tok, self.caches)
        return self.model.step(tok, self.caches)


class InferenceEngine:
    """持有模型与词表，按请求创建 Session 完成生成。"""

    def __init__(self, model, vocab, device: str = "cpu",
                 vocab_size: Optional[int] = None, draft=None,
                 kv_capacity: Optional[int] = None,
                 use_graph: Optional[bool] = None,
                 prefix_cache_size: Optional[int] = None):
        self.model = model
        if vocab is None:
            # 缺词表时退化到字节词表，保证框架可独立跑通（质量会差，仅兜底）
            from .tokenizer import ByteVocab
            vocab = ByteVocab()
        self.vocab = vocab
        self.device = device
        self.vocab_size = int(
            vocab_size
            or getattr(model, "vocab_size", 0)
            or getattr(vocab, "vocab_size", 0)
        )
        if self.vocab_size <= 0:
            raise ValueError("无法确定 vocab_size，请显式传入")
        # SilentDash 草稿模型（EngramDraft，纯查表）；None 表示不启用投机采样
        self.draft = draft
        if draft is not None:
            draft.eval()
        self.model.eval()
        # 可选 torch.compile（CLOUMI_COMPILE=1 才生效，默认原样返回）
        self._step_fn = maybe_compile(model.step)
        # 静态 KV 走模型内缓存，step_static 才是可被图捕获的入口
        _static = getattr(model, "step_static", None)
        self._step_static_fn = maybe_compile(_static) if _static else None
        # 静态 KV 容量（0=动态缓存）。CLOUMI_STATIC_KV=<cap> 可免改代码开启，
        # 只有「prompt + max_tokens ≤ cap」的请求才用；超出时回退动态缓存。
        if kv_capacity is None:
            raw = os.environ.get("CLOUMI_STATIC_KV", "").strip()
            kv_capacity = int(raw) if raw.isdigit() else 0
        self.kv_capacity = int(kv_capacity or 0)
        self._kv_fallback_warned = False
        # 可选：把单 token decode 录成 CUDA Graph（需同时启用静态 KV）
        if use_graph is None:
            from .graph_capture import graph_enabled

            use_graph = graph_enabled()
        self.use_graph = bool(use_graph)
        # 最近一次 generate_batch 的调度统计（批大小 / 抢占 / 串行回退）
        self.last_batch_stats: dict = {}
        # SSM 状态快照前缀缓存：命中即跳过该段 prefill。
        # Transformer 的 KV 是分页块，需要块级复制，不走这里。
        if getattr(model, "batched_decode_kind", "") != "ssm":
            self.prefix_cache = None
        elif prefix_cache_size is not None and int(prefix_cache_size) <= 0:
            self.prefix_cache = None
        else:
            self.prefix_cache = SSMStateCache(
                max_entries=16 if prefix_cache_size is None
                else int(prefix_cache_size))

    # ------------------------------------------------------------ 基础

    def encode(self, text: str) -> list[int]:
        return [t for t in self.vocab.encode(text) if 0 < t < self.vocab_size]

    def decode(self, ids) -> str:
        return self.vocab.decode(list(ids))

    def new_session(self, batch: int = 1,
                    capacity: Optional[int] = None) -> Session:
        # getattr 兜底：外部若绕过 __init__（如测试里的轻量替身）也能正常建会话
        graph = None
        if capacity and getattr(self, "use_graph", False):
            from .graph_capture import get_step_graph

            try:
                graph = get_step_graph(self.model, device=self.device,
                                       batch=batch, capacity=capacity)
            except Exception as exc:  # noqa: BLE001
                import warnings

                warnings.warn(f"CUDA Graph 捕获失败，回退 eager：{exc}")
                graph = None
        return Session(self.model, self.device, batch=batch,
                       step_fn=getattr(self, "_step_fn", None),
                       capacity=capacity,
                       static_step_fn=getattr(self, "_step_static_fn", None),
                       graph=graph)

    def _static_capacity(self, prompt_len: int, max_tokens: int) -> Optional[int]:
        """按请求预算决定是否使用静态 KV；容量不够时回退动态缓存。"""
        if not self.kv_capacity:
            return None
        if prompt_len + max_tokens <= self.kv_capacity:
            return self.kv_capacity
        if not self._kv_fallback_warned:
            import warnings

            warnings.warn(
                f"prompt {prompt_len} + max_tokens {max_tokens} 超过静态 KV 容量 "
                f"{self.kv_capacity}，本次回退动态缓存（增大 CLOUMI_STATIC_KV 可避免）")
            self._kv_fallback_warned = True
        return None

    def prefill(self, session: Session, ids: list[int]) -> torch.Tensor:
        """喂入 [SOS] + ids，返回最后一个位置的 logits [V]。

        模型自带 prefill（如 LlamaLM）时一次前向算完；否则回退逐 token step
        （Helix 的 SSM 状态无法从全量前向导出，只能递推）。
        """
        return self._prefill_session(session, [SOS] + list(ids))

    def _prefill_session(self, session: Session,
                         tokens: list[int]) -> torch.Tensor:
        """把 tokens 喂进 session，返回末位 logits [V]。

        SSM 模型可命中状态快照：整段已缓存时直接返回快照 logits，部分命中
        只递推剩余 token。快照只适用于动态、单序列 cache（静态 KV / CUDA
        Graph 的状态在模型内部，无法整份克隆）。
        """
        tok = torch.tensor([tokens], dtype=torch.long, device=self.device)
        pc = getattr(self, "prefix_cache", None)
        usable = (pc is not None and not session.static
                  and session.graph is None and session.batch == 1)
        if usable:
            n, snap, snap_logits = pc.lookup(tokens)
            if snap is not None:
                session.caches = clone_cache(snap)
                if n >= len(tokens):
                    session.pos = n
                    return snap_logits.clone()
                # 命中前缀之后的部分仍需递推
                logits = prefill_logits(self.model, tok[:, n:], session.caches)
                session.pos = len(tokens)
                pc.put(tokens, session.caches, logits[0])
                return logits[0]
        logits = prefill_logits(self.model, tok, session.caches)
        session.pos += tok.shape[1]
        if usable:
            pc.put(tokens, session.caches, logits[0])
        return logits[0]

    # ------------------------------------------------------------ 生成

    @torch.no_grad()
    def generate(self, prompt: str, cfg: Optional[SamplingConfig] = None,
                 stream: bool = False, return_steps: bool = False):
        """生成回答。

        stream=False -> GenerationResult
        stream=True  -> Iterator[str]（逐段增量文本），末尾附一个
                        {"__result__": GenerationResult} 供调用方取统计。
        """
        if stream:
            return self._stream(prompt, cfg, return_steps)
        result = GenerationResult(text="")
        for item in self._stream(prompt, cfg, return_steps):
            if isinstance(item, dict):
                result = item["__result__"]
            else:
                result.text += item
        return result

    @torch.no_grad()
    def _standard_tokens(self, prompt_ids: list[int], init_gen: list[int],
                         cfg: SamplingConfig, sampler: Sampler):
        """标准解码：增量 Session 逐 token 选择。

        prompt_ids 已含 SOS（_stream 统一拼好，silent-dash / early-rise 也用
        同一份），因此这里直接喂模型，不能再走 self.prefill（它会再加一个
        SOS，导致 standard 路径的输入与其它解码路径不一致）。
        """
        session = self.new_session(
            capacity=self._static_capacity(len(prompt_ids), cfg.max_tokens))
        logits = self._prefill_session(session, list(prompt_ids))
        gen = list(init_gen)
        for _ in range(cfg.max_tokens):
            # PAD/UNK/SOS/越界的屏蔽与重采由 sampler.safe_token 统一实现，
            # 与连续批处理共用同一份防御。
            tok = sampler.safe_token(logits, gen)
            if tok == EOS:
                return

            gen.append(tok)
            yield tok
            logits = session.step(tok)[0]

    @torch.no_grad()
    def _stream(self, prompt: str, cfg: Optional[SamplingConfig],
                return_steps: bool) -> Iterator:
        cfg = (cfg or SamplingConfig()).normalized()
        # 旧语义是全局播种；确定性采样改用每序列独立随机源，不再污染全局 RNG
        if cfg.seed is not None and not (cfg.deterministic or cfg.seq_seed is not None):
            torch.manual_seed(int(cfg.seed))
        sampler = Sampler(cfg, self.vocab, self.vocab_size)

        ids = self.encode(prompt)
        prefix = self.encode(cfg.force_prefix) if cfg.force_prefix else []
        prompt_ids = [SOS] + ids + prefix
        # 强制前缀不计入采样，但已属于输出文本，必须同步推进结构化约束状态
        sampler.prime(prefix)

        # 强制前缀已作为条件喂入，同时计入生成结果（不经过采样）
        gen: list[int] = list(prefix)
        steps: list[dict] = []
        out: list[str] = []
        # 增量解码：每 token 只解码新增字节，避免每步全量 decode(gen) 的 O(n²)
        dec = IncrementalDecoder(self.vocab)
        # 前缀文本原本并入第一个 delta 输出；生成 0 token 时仍为空
        pending = dec.feed_many(gen)
        t0 = time.perf_counter()
        ttft = 0.0
        stats: dict = {}
        taken: list = []

        if cfg.decode_mode == "silent-dash":
            if self.draft is None:
                raise ValueError(
                    "decode_mode=silent-dash 需要草稿模型："
                    "InferenceEngine(..., draft=EngramDraft(...)) 或 CLI --draft")
            source = silent_dash_stream(
                self.model, self.draft, prompt_ids, prefix, sampler,
                cfg.max_tokens, cfg.gamma, stats=stats)
        elif cfg.decode_mode == "early-rise":
            source = early_rise_stream(
                self.model, prompt_ids, prefix, sampler,
                cfg.max_tokens, cfg.early_threshold, taken=taken)
        elif cfg.decode_mode == "standard":
            source = self._standard_tokens(prompt_ids, prefix, cfg, sampler)
        else:
            raise ValueError(
                f"未知 decode_mode: {cfg.decode_mode}"
                "（可选 standard / silent-dash / early-rise）")

        for tok in source:
            gen.append(tok)
            delta = dec.feed(tok)
            if pending:
                delta = pending + delta
                pending = ""
            if delta:
                if ttft == 0.0:
                    ttft = (time.perf_counter() - t0) * 1000.0
                out.append(delta)
                yield delta

            if return_steps:
                steps.append({"pos": len(gen) - 1, "tok": int(tok), "char": delta})

        total_ms = (time.perf_counter() - t0) * 1000.0
        n_out = len(gen)
        if ttft == 0.0:
            ttft = total_ms
        if taken:
            stats = {"early": taken.count("early"),
                     "final": taken.count("final")}
        result = GenerationResult(
            text="".join(out),
            prompt_tokens=len(ids),
            completion_tokens=n_out,
            ttft_ms=round(ttft, 2),
            total_ms=round(total_ms, 2),
            tokens_per_s=round(n_out / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0,
            steps=steps,
            decode_mode=cfg.decode_mode,
            decode_stats=stats,
        )
        yield {"__result__": result}

    # ------------------------------------------------------------ 批处理

    @torch.no_grad()
    def generate_batch(self, prompts, cfgs=None, max_batch: int = 8,
                       max_seq: int = 2048, return_steps: bool = False,
                       paged: bool = False) -> list:
        """连续批处理：一次前向推进多条请求，返回与 prompts 同序的结果。

        限制（显式，不做隐式降级）：
        - 只支持 standard 解码；silent-dash / early-rise 是单序列算法，
          请逐条调用 generate()；
        - 模型不支持真批时（未声明 ``supports_batched_decode``）调度器自动
          串行，结果与逐条 generate 一致，只是并发度不提升（见
          last_batch_stats）。
        - ``paged=True``：KV 存进分页块池（容量可精确核算），代价是每步一次
          gather 拷贝且无法批内拼装（强制串行）。
        """
        from .scheduler import ContinuousBatcher

        prompts = list(prompts)
        if not prompts:
            return []
        cfgs = list(cfgs) if cfgs is not None else [None] * len(prompts)
        if len(cfgs) != len(prompts):
            raise ValueError(
                f"cfgs 长度 {len(cfgs)} 与 prompts {len(prompts)} 不一致")

        batcher = ContinuousBatcher(
            self.model, self.vocab, self.vocab_size, device=self.device,
            max_batch=max_batch, max_seq=max_seq, return_steps=return_steps,
            paged=paged, prefix_cache=getattr(self, "prefix_cache", None))
        rids = []
        for prompt, raw in zip(prompts, cfgs):
            cfg = (raw or SamplingConfig()).normalized()
            if cfg.decode_mode != "standard":
                raise ValueError(
                    f"generate_batch 只支持 standard 解码，收到 {cfg.decode_mode}；"
                    "silent-dash / early-rise 请逐条 generate()")
            ids = self.encode(prompt)
            prefix = self.encode(cfg.force_prefix) if cfg.force_prefix else []
            rids.append(batcher.add(ids, cfg, prefix=prefix))
        out = batcher.run()
        self.last_batch_stats = dict(batcher.stats)
        return [out[r] for r in rids]

    # ------------------------------------------------------------ 基准

    @torch.no_grad()
    def bench(self, prompt: str = "你好", max_tokens: int = 64,
              repeats: int = 3, decode_mode: str = "standard",
              gamma: int = 4, early_threshold: float = 0.9) -> dict:
        """粗粒度性能基准：TTFT / 生成速度（不含预热的第一轮）。

        额外报告权重常驻字节与峰值内存；CPU 无统一分配器统计，峰值来自
        ``tracemalloc``（只覆盖 Python 侧分配），因此带上 ``peak_mem_scope``
        标明口径，避免把两种数字混着比较。
        """
        import tracemalloc

        cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0,
                             ban_leading_punct=False, max_tokens=max_tokens,
                             decode_mode=decode_mode, gamma=gamma,
                             early_threshold=early_threshold)
        backend = getattr(self.model, "model", self.model)
        try:
            weight_bytes = sum(p.numel() * p.element_size()
                               for p in backend.parameters())
        except AttributeError:
            weight_bytes = 0
        use_cuda = (torch.cuda.is_available()
                    and str(getattr(self, "device", "")).startswith("cuda"))
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            scope = "cuda"
        else:
            tracemalloc.start()
            scope = "cpu-tracemalloc"

        runs = []
        try:
            self.generate("预热", cfg)
            for _ in range(repeats):
                r = self.generate(prompt, cfg)
                runs.append({"ttft_ms": r.ttft_ms, "total_ms": r.total_ms,
                             "tokens_per_s": r.tokens_per_s,
                             "completion_tokens": r.completion_tokens,
                             "decode_mode": r.decode_mode,
                             "decode_stats": r.decode_stats})
        finally:
            if use_cuda:
                peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20
            else:
                peak_mb = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
        return {
            "runs": runs,
            "avg_tokens_per_s": round(
                sum(r["tokens_per_s"] for r in runs) / max(1, len(runs)), 2),
            "weight_bytes": weight_bytes,
            "weight_mib": round(weight_bytes / 2 ** 20, 2),
            "peak_mem_mb": round(peak_mb, 2),
            "peak_mem_scope": scope,
        }
