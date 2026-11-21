"""同机多副本 + 前缀哈希路由。

为什么按前缀 hash 而不是轮询：SSM 的状态快照缓存挂在 engine 上，只有把
「同一前缀」的请求稳定送到同一副本，才能命中快照。前缀不同时 hash 自然把
负载摊到不同副本，因此不需要额外的负载均衡。

约定：
- 路由只依赖 prompt 的前 ``route_tokens`` 个 token（crc32 → 副本下标），
  同一前缀永远同一副本；副本内仍走连续批处理。
- 副本共享同一份权重（只读推理），因此多副本不额外占权重内存；它的收益是
  前缀缓存分区 + 独立的批处理队列。跨设备副本需要各自一份权重，走
  ``build_replicas(..., devices=[...])``。
"""

from __future__ import annotations

import copy
import zlib
from typing import List, Optional, Sequence

from .engine import GenerationResult, InferenceEngine
from .sampling import SamplingConfig


class _AggPrefixCache:
    """把各副本的前缀缓存统计合成一份，供 /healthz 直接读取。"""

    def __init__(self, engines: Sequence[InferenceEngine]):
        self._engines = list(engines)

    def stats(self) -> dict:
        total = {"hits": 0, "misses": 0, "saved_tokens": 0, "entries": 0}
        for eng in self._engines:
            pc = getattr(eng, "prefix_cache", None)
            if pc is None:
                continue
            for k in total:
                total[k] += int(pc.stats().get(k, 0))
        return total


class ReplicaPool:
    """N 个 engine 副本，按 prompt 前缀 hash 保持亲和（接口与 engine 对齐）。"""

    def __init__(self, engines: Sequence[InferenceEngine],
                 route_tokens: int = 64):
        if not engines:
            raise ValueError("ReplicaPool 至少需要 1 个 engine")
        kinds = {getattr(e.model, "batched_decode_kind", "")
                 for e in engines}
        if len(kinds) > 1:
            raise ValueError(f"副本的 cache 类型不一致: {sorted(kinds)}")
        self.engines = list(engines)
        self.route_tokens = max(1, int(route_tokens))
        base = self.engines[0]
        self.model = base.model
        self.vocab = base.vocab
        self.vocab_size = base.vocab_size
        self.device = base.device
        self.draft = base.draft
        self.prefix_cache = _AggPrefixCache(self.engines)
        self.last_batch_stats: dict = {}

    # ------------------------------------------------------------ 基础

    def __len__(self) -> int:
        return len(self.engines)

    def encode(self, text: str) -> List[int]:
        return self.engines[0].encode(text)

    def decode(self, ids) -> str:
        return self.engines[0].decode(ids)

    def _route_id(self, ids: Sequence[int]) -> int:
        h = 0
        for t in list(ids)[:self.route_tokens]:
            h = zlib.crc32(int(t).to_bytes(4, "little", signed=False), h)
        return h % len(self.engines)

    def pick(self, ids: Sequence[int]) -> int:
        """按 token 前缀选副本下标；同一前缀恒等。"""
        return self._route_id(ids)

    def pick_text(self, text: str) -> int:
        return self._route_id(self.encode(text))

    # ------------------------------------------------------------ 生成

    def generate(self, prompt: str, cfg: Optional[SamplingConfig] = None,
                 stream: bool = False, return_steps: bool = False):
        idx = self.pick_text(prompt)
        return self.engines[idx].generate(
            prompt, cfg, stream=stream, return_steps=return_steps)

    def generate_batch(self, prompts, cfgs=None, max_batch: int = 8,
                       max_seq: int = 2048, return_steps: bool = False,
                       paged: bool = False) -> list:
        """按前缀分组后分别批处理，再按原顺序拼回。"""
        prompts = list(prompts)
        if not prompts:
            return []
        cfgs = list(cfgs) if cfgs is not None else [None] * len(prompts)
        if len(cfgs) != len(prompts):
            raise ValueError(
                f"cfgs 长度 {len(cfgs)} 与 prompts {len(prompts)} 不一致")

        groups: dict = {}
        for i, prompt in enumerate(prompts):
            groups.setdefault(self.pick_text(prompt), []).append(i)

        out: List[Optional[GenerationResult]] = [None] * len(prompts)
        merged = {"replicas": len(self.engines), "groups": len(groups),
                  "max_batch_seen": 0, "prefix_hits": 0,
                  "prefix_tokens_saved": 0, "preempted": 0,
                  "serial": True, "paged": bool(paged)}
        for idx, rows in groups.items():
            eng = self.engines[idx]
            res = eng.generate_batch(
                [prompts[i] for i in rows], [cfgs[i] for i in rows],
                max_batch=max_batch, max_seq=max_seq,
                return_steps=return_steps, paged=paged)
            for i, r in zip(rows, res):
                out[i] = r
            st = eng.last_batch_stats or {}
            merged["max_batch_seen"] = max(
                merged["max_batch_seen"], int(st.get("max_batch_seen", 0)))
            for k in ("prefix_hits", "prefix_tokens_saved", "preempted"):
                merged[k] += int(st.get(k, 0))
            merged["serial"] = merged["serial"] and bool(st.get("serial", True))
            merged["paged"] = merged["paged"] or bool(st.get("paged", False))
        self.last_batch_stats = merged
        return out  # type: ignore[return-value]

    def stats(self) -> dict:
        return {
            "replicas": len(self.engines),
            "prefix_cache": self.prefix_cache.stats(),
            "last_batch": dict(self.last_batch_stats),
        }


def build_replicas(model, vocab, device: str = "cpu",
                   replicas: int = 1, devices: Optional[Sequence[str]] = None,
                   route_tokens: int = 64,
                   vocab_size: Optional[int] = None,
                   prefix_cache_size: Optional[int] = None,
                   draft=None) -> ReplicaPool:
    """构建副本池：同设备共享权重，多设备各持一份（deepcopy）。

    draft 是无状态查表（EngramDraft），各副本共用同一个实例即可。
    """
    n = max(1, int(replicas))
    devices = list(devices or [device] * n)
    if len(devices) != n:
        raise ValueError(f"devices 数量 {len(devices)} 与 replicas {n} 不一致")
    if vocab_size is None:
        vocab_size = (getattr(model, "vocab_size", 0)
                      or getattr(vocab, "vocab_size", 0) or None)
    engines = []
    for dev in devices:
        m = model if dev == devices[0] else copy.deepcopy(model).to(dev)
        engines.append(InferenceEngine(
            m, vocab, device=dev, vocab_size=vocab_size, draft=draft,
            prefix_cache_size=prefix_cache_size))
    return ReplicaPool(engines, route_tokens=route_tokens)
