"""SSM 状态快照前缀缓存。

Transformer 的前缀缓存复用按 token 增长的 KV block；SSM（Helix）只有大小
固定的递推状态 + 窗口 KV，所以缓存对象是「处理完某段前缀后的整份 cache
快照」。快照大小与序列长度无关，命中后直接克隆即可跳过该段 prefill。

只对 SSM 生效：Llama 的 KV 是分页块，需要块级复制与引用计数，不走这里。
"""

from __future__ import annotations

import zlib
from collections import OrderedDict
from typing import Tuple

import torch


def clone_cache(cache):
    """深拷贝 cache：张量 clone，非张量（mod / pend 等）原样共享。

    step 会原地改写 cache，因此命中快照必须先克隆，不能把缓存对象直接
    交给某条序列。
    """
    out = []
    for layer in cache:
        c = {}
        for key, val in layer.items():
            c[key] = val.detach().clone() if torch.is_tensor(val) else val
        out.append(c)
    return out


class SSMStateCache:
    """按 token 前缀索引的 LRU 快照缓存。

    ``lookup`` 返回最长已缓存前缀的长度与快照；因为快照的 ``pos`` 已经推进到
    该前缀末尾，命中后只需对剩余 token 继续 prefill。
    """

    def __init__(self, max_entries: int = 16, min_tokens: int = 8,
                 max_tokens: int = 8192):
        self.max_entries = max(0, int(max_entries))
        self.min_tokens = max(1, int(min_tokens))
        self.max_tokens = max(self.min_tokens, int(max_tokens))
        # key(hash) -> (tokens, cache 快照, 末位 logits)
        self._d = OrderedDict()
        # 序号用于淘汰；hash 只做索引，命中前会用完整 token 序列校验
        self.hits = 0
        self.misses = 0
        self.saved_tokens = 0

    def enabled(self) -> bool:
        return self.max_entries > 0

    @staticmethod
    def _rolling(tokens):
        """滚动 crc32：第 i 项对应 tokens[:i+1]，避免每次重算前缀。"""
        h = 0
        out = []
        for t in tokens:
            h = zlib.crc32(int(t).to_bytes(4, "little", signed=False), h)
            out.append(h)
        return out

    def lookup(self, tokens):
        """返回 (命中长度, cache 快照, 末位 logits)；未命中为 (0, None, None)。"""
        if not self.enabled():
            return 0, None, None
        toks = [int(t) for t in tokens]
        if len(toks) < self.min_tokens:
            self.misses += 1
            return 0, None, None
        keys = self._rolling(toks)
        for i in range(len(toks) - 1, self.min_tokens - 2, -1):
            item = self._d.get(keys[i])
            if item is None:
                continue
            if item[0] != tuple(toks[:i + 1]):
                continue            # hash 冲突：继续找更短的前缀
            self._d.move_to_end(keys[i])
            self.hits += 1
            self.saved_tokens += i + 1
            return i + 1, item[1], item[2]
        self.misses += 1
        return 0, None, None

    def put(self, tokens, cache, logits) -> None:
        """缓存「处理完 tokens 整段后」的状态，超限按 LRU 淘汰。"""
        if not self.enabled():
            return
        toks = tuple(int(t) for t in tokens)
        if len(toks) < self.min_tokens or len(toks) > self.max_tokens:
            return
        key = self._rolling(toks)[-1]
        self._d[key] = (toks, clone_cache(cache), logits.detach().clone())
        self._d.move_to_end(key)
        while len(self._d) > self.max_entries:
            self._d.popitem(last=False)

    def stats(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "saved_tokens": self.saved_tokens,
            "entries": len(self._d),
        }

    def clear(self) -> None:
        self._d.clear()
        self.hits = self.misses = self.saved_tokens = 0
