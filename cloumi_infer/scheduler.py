"""连续批处理调度：多序列共享一次前向，动态增删。

三条显式约束（不做隐式降级）：

1. **只有声明 ``supports_batched_decode`` 的模型才做真批**。Llama 系的
   cache 可以沿 batch 维拼装（位置由 ``cache["pos"]`` 表达，padding 由
   ``cache["mask"]`` 屏蔽）；Helix 的 SSM 状态大小固定，按 ``batched_decode_kind``
   走固定状态拼批（``pos`` 张量化后按行传入）。未声明的模型退化为串行
   （``stats["serial"] = True``）。
2. **只有 standard 解码可批**。silent-dash / early-rise 是单序列算法，
   ``InferenceEngine.generate_batch`` 直接拒绝。
3. **超 ``max_seq`` 的序列被抢占**（``finish_reason="preempted"``），
   不静默截断；抢占次数计入 ``stats["preempted"]``。

批内重排：每步把各序列的 KV 左侧 pad 到等长后拼成 ``[B, H, T, hd]``，
真实 KV 靠右，新 token 追加在最右，因此 step 后只需取尾部切片即可拆回，
无需搬运数据。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .engine import GenerationResult
from .kv_cache import PagedCacheList, PagedKVCache
from .model_base import prefill_logits
from .prefix_cache import clone_cache
from .sampling import EOS, SOS, Sampler, SamplingConfig
from .tokenizer import IncrementalDecoder


@dataclass
class Sequence:
    """一条在途请求的状态。"""

    rid: str
    prompt_ids: List[int]
    cfg: SamplingConfig
    gen_ids: List[int] = field(default_factory=list)
    sampler: Optional[Sampler] = None
    generator: Optional[torch.Generator] = None
    cache: Optional[list] = None
    logits: Optional[torch.Tensor] = None     # [V]：下一个 token 的 logits
    pos: int = 0                              # 已喂入 cache 的 token 数
    prompt_tokens: int = 0
    finished: bool = False
    finish_reason: str = ""
    steps: List[dict] = field(default_factory=list)
    out_text: str = ""
    t0: float = 0.0
    ttft_ms: float = 0.0
    # 增量解码（避免每步全量 decode(gen_ids) 的 O(n²)）
    dec: Optional[IncrementalDecoder] = None
    pending_text: str = ""


class ContinuousBatcher:
    """把多个请求拼成一批逐 token 推进，序列到达终点即退出本批。"""

    def __init__(self, model, vocab, vocab_size: int, device="cpu",
                 max_batch: int = 8, max_seq: int = 2048,
                 prefill_chunk: int = 256, dtype=None,
                 return_steps: bool = False, paged: bool = False,
                 paged_blocks: Optional[int] = None,
                 paged_block_size: int = 16,
                 prefix_cache=None):
        self.model = model
        self.vocab = vocab
        self.vocab_size = int(vocab_size)
        self.device = self._resolve_device(model, device)
        self.dtype = dtype
        self.max_seq = max(1, int(max_seq))
        self.prefill_chunk = max(1, int(prefill_chunk))
        self.return_steps = bool(return_steps)
        self.supports_batch = bool(
            getattr(model, "supports_batched_decode", False))
        # 不支持真批的模型强制串行：批大小 1 时不会走 padding/mask 路径
        self.max_batch = 1 if not self.supports_batch else max(1, int(max_batch))

        # 分页 KV：KV 只存块池，每步 gather 成连续视图。分页池按 rid 分配块，
        # 因此每条序列的 cache 不可批内拼装，强制串行（批处理留给连续 KV）。
        # 只对 torch LlamaLM 生效（有 rotary；aether 图后端 cache 是 numpy）。
        self.paged = (bool(paged) and hasattr(model, "rotary")
                      and hasattr(model, "num_kv_heads"))
        self.paged_pool: Optional[PagedKVCache] = None
        if self.paged:
            block_size = max(1, int(paged_block_size))
            cap_tokens = self.max_seq * max(1, int(max_batch))
            blocks = int(paged_blocks or (math.ceil(cap_tokens / block_size) + 8))
            self.paged_pool = PagedKVCache(
                int(getattr(model, "num_layers")), int(model.num_kv_heads),
                int(model.head_dim), num_blocks=blocks, block_size=block_size,
                dtype=torch.float32, device=self.device)
            self.max_batch = 1

        self._cache_dtype = torch.float32
        try:
            self._cache_dtype = next(model.parameters()).dtype
        except (StopIteration, AttributeError):
            pass

        self._pending: List[Sequence] = []
        self._active: Dict[str, Sequence] = {}
        self._cancelled = set()
        self._lock = threading.Lock()
        self._counter = 0
        # SSM 状态快照前缀缓存（仅非分页的 SSM 模型；Llama 的 KV 是分页块）
        self.prefix_cache = (prefix_cache if
                             (prefix_cache is not None and not self.paged
                              and getattr(model, "batched_decode_kind", "") == "ssm")
                             else None)
        self.stats = {
            "added": 0,
            "finished": 0,
            "cancelled": 0,
            "preempted": 0,
            "rounds": 0,
            "max_batch_seen": 0,
            "serial": not self.supports_batch,
            "paged": self.paged,
            "prefix_hits": 0,
            "prefix_tokens_saved": 0,
        }

    @staticmethod
    def _resolve_device(model, device):
        if device in (None, "", "auto"):
            try:
                return next(model.parameters()).device
            except (StopIteration, AttributeError):
                return torch.device("cpu")
        try:
            return torch.device(device)
        except (RuntimeError, TypeError):
            return torch.device("cpu")

    # ------------------------------------------------------------ 入队

    def add(self, prompt_ids: List[int], cfg: Optional[SamplingConfig] = None,
            prefix: Optional[List[int]] = None,
            rid: Optional[str] = None) -> str:
        cfg = (cfg or SamplingConfig()).normalized()
        with self._lock:
            self._counter += 1
            rid = rid or f"seq-{self._counter}"
            if rid in self._active or any(s.rid == rid for s in self._pending):
                raise ValueError(f"重复的 rid: {rid}")
            generator = torch.Generator(device=self.device.type)
            if cfg.seed is not None:
                generator.manual_seed(int(cfg.seed))
            sampler = Sampler(cfg, self.vocab, self.vocab_size)
            # 强制前缀不经采样但已属于输出，必须推进结构化约束状态
            sampler.prime(prefix or [])
            seq = Sequence(
                rid=rid,
                prompt_ids=list(prompt_ids),
                cfg=cfg,
                gen_ids=list(prefix or []),
                sampler=sampler,
                generator=generator,
                prompt_tokens=len(prompt_ids),
                t0=time.perf_counter(),
            )
            seq.dec = IncrementalDecoder(self.vocab)
            # 强制前缀原本并入首个 delta；生成 0 token 时结果仍为空
            seq.pending_text = seq.dec.feed_many(seq.gen_ids)
            self._pending.append(seq)
            self.stats["added"] += 1
        return rid

    def cancel(self, rid: str) -> bool:
        """标记取消；已在队列中的序列会在下一轮被收尾并释放 cache。"""
        with self._lock:
            if rid not in self._active and not any(
                    s.rid == rid for s in self._pending):
                return False
            self._cancelled.add(rid)
            return True

    # ------------------------------------------------------------ 主循环

    def run(self) -> Dict[str, GenerationResult]:
        while True:
            self._drain()
            todo = [s for s in self._active.values() if not s.finished]
            if not todo:
                break
            self.stats["rounds"] += 1

            ready: List[Sequence] = []
            for s in todo:
                if s.rid in self._cancelled:
                    self._finish(s, "cancelled")
                    continue
                if s.cache is None:
                    n_tokens = 1 + len(s.prompt_ids) + len(s.gen_ids)
                    if n_tokens > self.max_seq:
                        self._finish(s, "preempted")
                        continue
                    self._prefill(s)
                if s.pos >= self.max_seq:
                    self._finish(s, "preempted")
                    continue
                if s.logits is None:
                    self._finish(s, "length")
                    continue
                ready.append(s)

            if not ready:
                continue

            # 1) 采样：各序列用自己的 sampler，保证配置/温度互不串
            stepped = []
            for s in ready:
                tok = s.sampler.safe_token(s.logits, s.gen_ids,
                                          generator=s.generator)
                s.logits = None
                if tok == EOS:
                    self._finish(s, "stop")
                    continue
                self._emit(s, tok)
                if len(s.gen_ids) >= s.cfg.max_tokens:
                    self._finish(s, "length")
                    continue
                stepped.append((s, tok))

            if not stepped:
                continue

            # 2) 一次前向推进整批
            batch = min(self.max_batch, len(stepped))
            for i in range(0, len(stepped), batch):
                chunk = stepped[i:i + batch]
                self.stats["max_batch_seen"] = max(
                    self.stats["max_batch_seen"], len(chunk))
                logits = self._batched_step(chunk)
                for (s, _), row in zip(chunk, logits):
                    if not s.finished:
                        s.logits = row

        out: Dict[str, GenerationResult] = {}
        for s in self._active.values():
            out[s.rid] = self._result(s)
        self._active.clear()
        return out

    # ------------------------------------------------------------ 预填充

    def _prefill(self, s: Sequence) -> None:
        # gen_ids 初始即 force_prefix（与 engine._stream 的语义一致）
        tokens = [SOS] + list(s.prompt_ids) + list(s.gen_ids)
        pc = self.prefix_cache
        if pc is not None:
            n, snap, snap_logits = pc.lookup(tokens)
            if snap is not None:
                # 快照被 step 原地改写，必须克隆后再交给序列
                s.cache = clone_cache(snap)
                s.pos = n
                self.stats["prefix_hits"] += 1
                self.stats["prefix_tokens_saved"] += n
                if n >= len(tokens):
                    s.logits = snap_logits.clone()
                    return
                logits = prefill_logits(
                    self.model,
                    torch.tensor([tokens[n:]], dtype=torch.long,
                                 device=self.device),
                    s.cache)
                s.pos = len(tokens)
                s.logits = logits[0]
                pc.put(tokens, s.cache, s.logits)
                return
        if self.paged:
            s.cache = PagedCacheList(self.paged_pool, s.rid, dtype=self._cache_dtype)
        else:
            s.cache = self.model.create_cache(
                batch=1, device=self.device, dtype=self.dtype)
        logits = None
        for i in range(0, len(tokens), self.prefill_chunk):
            chunk = torch.tensor([tokens[i:i + self.prefill_chunk]],
                                 dtype=torch.long, device=self.device)
            logits = prefill_logits(self.model, chunk, s.cache)
            self._flush_paged(s)
        s.pos = len(tokens)
        s.logits = logits[0] if logits is not None else None
        if pc is not None and s.logits is not None:
            pc.put(tokens, s.cache, s.logits)

    def _flush_paged(self, s: Sequence) -> None:
        """分页模式：把本步新增 KV 写进块池（连续 KV 无需处理）。"""
        if isinstance(s.cache, PagedCacheList):
            s.cache.flush()

    # ------------------------------------------------------------ 批内前向

    def _batched_step(self, chunk) -> torch.Tensor:
        """chunk: [(Sequence, token)] -> logits [B, V]。"""
        seqs = [s for s, _ in chunk]
        # [B, 1]：模型 step 把 1D 输入当单序列 [1, S]，必须显式给出 batch 维
        tok = torch.tensor([t for _, t in chunk], dtype=torch.long,
                           device=self.device).view(-1, 1)
        if len(seqs) == 1:
            logits = self.model.step(tok, seqs[0].cache)
            seqs[0].pos += 1
            self._flush_paged(seqs[0])
            return logits

        if getattr(self.model, "batched_decode_kind", "") == "ssm":
            return self._batched_step_ssm(seqs, tok)

        lens = [int(s.cache[0]["k"].shape[2]) for s in seqs]
        max_len = max(lens)
        merged = []
        for layer in range(len(seqs[0].cache)):
            ref = seqs[0].cache[layer]["k"]
            heads, hd = ref.shape[1], ref.shape[3]
            k = torch.zeros(len(seqs), heads, max_len, hd,
                            dtype=ref.dtype, device=ref.device)
            v = torch.zeros_like(k)
            mask = torch.zeros(len(seqs), max_len, dtype=torch.bool,
                               device=ref.device)
            for i, s in enumerate(seqs):
                n = lens[i]
                if n:
                    k[i, :, max_len - n:, :] = s.cache[layer]["k"][0]
                    v[i, :, max_len - n:, :] = s.cache[layer]["v"][0]
                mask[i, max_len - n:] = True
            merged.append({
                "k": k, "v": v, "len": max_len, "mask": mask,
                "pos": torch.tensor(lens, dtype=torch.long, device=ref.device),
            })

        logits = self.model.step(tok, merged)

        # 新 token 追加在最右，取尾部 n+1 个即还原该序列的 KV
        grown = merged[0]["k"].shape[2]
        for i, s in enumerate(seqs):
            n = lens[i]
            start = grown - n - 1          # 最后 n+1 个（含新 token）
            for layer, c in enumerate(merged):
                s.cache[layer]["k"] = c["k"][i:i + 1, :, start:, :].contiguous()
                s.cache[layer]["v"] = c["v"][i:i + 1, :, start:, :].contiguous()
                s.cache[layer]["len"] = n + 1
                s.cache[layer].pop("mask", None)
                s.cache[layer].pop("pos", None)
            s.pos += 1
        return logits

    # SSM 模型的逐序列状态：大小固定，合批只需沿 batch 维 cat
    _SSM_BATCH_KEYS = ("ssm", "k", "v", "mem_k", "mem_v",
                       "pfc_sum", "pfc_n", "prev_x")

    def _batched_step_ssm(self, seqs, tok) -> torch.Tensor:
        """SSM 合批：固定状态拼装，绝对位置按序列分别传入。

        与 Transformer 的区别：窗口 KV 不随长度增长，无需 pad/mask，也无需
        步后裁剪。engram 的 n-gram 历史与 MSM 的待写入状态无法按行对齐，
        这两种配置下回退逐条 step（结果正确，仅少一次合批）。
        """
        base = seqs[0].cache
        for c in base:
            if "hist" in c or c.get("pend") is not None:
                outs = []
                for i, s in enumerate(seqs):
                    outs.append(self.model.step(tok[i:i + 1], s.cache))
                    s.pos += 1
                return torch.cat(outs, dim=0)

        merged = []
        for layer, ref in enumerate(base):
            m = {}
            for key in self._SSM_BATCH_KEYS:
                if key in ref:
                    m[key] = torch.cat([s.cache[layer][key] for s in seqs], dim=0)
            # 位置/计数是 [1] 张量（旧检查点可能是 int），统一拼成 [B]
            for key in ("pos", "mem_w", "mem_n"):
                if key in ref:
                    m[key] = torch.cat([
                        torch.as_tensor(s.cache[layer][key], dtype=torch.long,
                                        device=tok.device).reshape(-1)
                        for s in seqs])
            for key, val in ref.items():
                if key not in m:
                    m[key] = val        # 模型级状态（如 mod），整批共享
            merged.append(m)

        logits = self.model.step(tok, merged)

        for i, s in enumerate(seqs):
            for layer, m in enumerate(merged):
                out = {}
                for key, val in m.items():
                    if key in self._SSM_BATCH_KEYS or key in ("pos", "mem_w", "mem_n"):
                        out[key] = val[i:i + 1].contiguous()
                    else:
                        out[key] = val
                s.cache[layer] = out
            s.pos += 1
        return logits

    # ------------------------------------------------------------ 收尾

    def _emit(self, s: Sequence, tok: int) -> None:
        s.gen_ids.append(tok)
        if s.dec is None:
            s.dec = IncrementalDecoder(self.vocab)
        delta = s.dec.feed(tok)
        if s.pending_text:
            delta = s.pending_text + delta
            s.pending_text = ""
        s.out_text += delta
        if delta and s.ttft_ms == 0.0:
            s.ttft_ms = (time.perf_counter() - s.t0) * 1000.0
        if self.return_steps:
            s.steps.append({"pos": len(s.gen_ids) - 1,
                            "tok": int(tok), "char": delta})

    def _finish(self, s: Sequence, reason: str) -> None:
        if s.finished:
            return
        s.finished = True
        s.finish_reason = reason
        s.logits = None
        self.stats["finished"] += 1
        if reason == "cancelled":
            self.stats["cancelled"] += 1
        elif reason == "preempted":
            self.stats["preempted"] += 1
        if isinstance(s.cache, PagedCacheList):
            self.paged_pool.free(s.rid)
        s.cache = None

    def _result(self, s: Sequence) -> GenerationResult:
        total_ms = (time.perf_counter() - s.t0) * 1000.0
        n_out = len(s.gen_ids)
        ttft = s.ttft_ms or total_ms
        return GenerationResult(
            text=s.out_text if s.out_text else self.vocab.decode(list(s.gen_ids)),
            prompt_tokens=s.prompt_tokens,
            completion_tokens=n_out,
            ttft_ms=round(ttft, 2),
            total_ms=round(total_ms, 2),
            tokens_per_s=(round(n_out / (total_ms / 1000.0), 2)
                          if total_ms > 0 else 0.0),
            steps=s.steps,
            decode_mode="standard",
            decode_stats={"finish_reason": s.finish_reason,
                          "serial": self.stats["serial"]},
            finish_reason=s.finish_reason or "stop",
        )

    def _drain(self) -> None:
        with self._lock:
            items, self._pending = self._pending, []
        for s in items:
            self._active[s.rid] = s
