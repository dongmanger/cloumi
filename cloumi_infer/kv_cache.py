"""分页 KV cache：固定大小块 + 按需分配，支持 fp16 / int8 存储。

为什么要分页：连续批处理里序列不断增删，若每条序列各持一段连续
``[1, H, T, hd]``，空间会随最长序列碎片化增长；分页把 KV 切成固定块，
按需分配、整块回收，容量可精确核算（写满即抛错，不静默截断）。

范围说明：本类本身只负责 **KV 的存储与寻址**（block_table / gather）。要让模型
真正在分页块上做 attention，需要内核级支持；torch 路径由 `PagedCacheList`
把分页池包装成模型 cache（每步 gather 成连续视图），用于容量精确核算与
长上下文场景，代价是每步一次 gather 拷贝。

存储布局：``k[layer]`` / ``v[layer]`` 形状 ``[num_blocks, block_size, H, hd]``，
块号全局共享（同一块号在所有层指向同一逻辑位置），因此 ``block_table``
每层通用。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch


class PagedCacheFullError(RuntimeError):
    """块池耗尽：需要扩容或抢占，不允许静默截断序列。"""


class PagedKVCache:
    """按块管理的 KV 存储。

    dtype:
        - ``torch.float16`` / ``torch.float32``：原样存储；
        - ``torch.int8``：按 ``k_scale`` / ``v_scale``（每层每头）做对称量化，
          gather 时反量化回 float32。scale 由调用方通过 ``set_scales`` 标定，
          默认 1.0（此时等价于把数值钳到 [-127,127]）。
    """

    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 num_blocks: int, block_size: int = 16,
                 dtype: torch.dtype = torch.float16, device="cpu"):
        if num_layers <= 0 or num_heads <= 0 or head_dim <= 0:
            raise ValueError("num_layers / num_heads / head_dim 必须为正")
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks / block_size 必须为正")
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.dtype = dtype
        self.device = torch.device(device)
        storage = torch.int8 if dtype == torch.int8 else dtype
        shape = (self.num_blocks, self.block_size, self.num_heads, self.head_dim)
        self.k: List[torch.Tensor] = [
            torch.zeros(shape, dtype=storage, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v: List[torch.Tensor] = [
            torch.zeros(shape, dtype=storage, device=self.device)
            for _ in range(self.num_layers)
        ]
        # int8 需要每层每头的对称量化 scale
        self.k_scale = torch.ones(self.num_layers, self.num_heads,
                                  dtype=torch.float32, device=self.device)
        self.v_scale = torch.ones(self.num_layers, self.num_heads,
                                  dtype=torch.float32, device=self.device)
        self._free: List[int] = list(range(self.num_blocks - 1, -1, -1))
        self._tables: Dict[str, List[int]] = {}
        self._lengths: Dict[str, int] = {}
        self.allocations = 0

    # ------------------------------------------------------------ 分配

    def _blocks_for(self, n_tokens: int) -> int:
        return (int(n_tokens) + self.block_size - 1) // self.block_size

    def allocate(self, rid: str, length: int = 0) -> List[int]:
        """为序列 rid 预留可容纳 length 个 token 的块，返回 block_table。"""
        if rid in self._tables:
            raise KeyError(f"序列已分配: {rid}")
        need = self._blocks_for(length)
        if need > len(self._free):
            raise PagedCacheFullError(
                f"KV 块不足：需要 {need}，空闲 {len(self._free)}"
                f"（block_size={self.block_size}, num_blocks={self.num_blocks}）")
        table = [self._free.pop() for _ in range(need)]
        self._tables[rid] = table
        self._lengths[rid] = int(length)
        self.allocations += 1
        return list(table)

    def free(self, rid: str) -> None:
        """归还序列占用的全部块（幂等）。"""
        for blk in self._tables.pop(rid, []):
            self._free.append(blk)
        self._lengths.pop(rid, None)

    def _grow(self, rid: str, n_tokens: int) -> List[int]:
        table = self._tables[rid]
        need = self._blocks_for(n_tokens)
        while len(table) < need:
            if not self._free:
                raise PagedCacheFullError(
                    f"KV 块不足：序列 {rid} 需要 {need} 块，"
                    f"当前 {len(table)}，空闲 0")
            table.append(self._free.pop())
        return table

    # ------------------------------------------------------------ 写入/读取

    def _encode(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if self.dtype == torch.int8:
            q = torch.round(x.float() / scale.view(1, -1, 1))
            return torch.clamp(q, -127.0, 127.0).to(torch.int8)
        return x.to(self.dtype)

    def _decode(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if self.dtype == torch.int8:
            return x.float() * scale.view(1, -1, 1)
        return x

    def append(self, rid: str, layer: int, k: torch.Tensor,
               v: torch.Tensor) -> int:
        """把 k/v ``[T, H, hd]``（或 ``[H, hd]``）追加到序列末尾，返回新长度。"""
        if rid not in self._tables:
            raise KeyError(f"序列未分配: {rid}")
        k = k.reshape(-1, self.num_heads, self.head_dim)
        v = v.reshape(-1, self.num_heads, self.head_dim)
        if k.shape[0] != v.shape[0]:
            raise ValueError(f"k/v token 数不一致: {k.shape[0]} vs {v.shape[0]}")
        start = self._lengths[rid]
        end = start + k.shape[0]
        table = self._grow(rid, end)
        for t in range(k.shape[0]):
            pos = start + t
            blk, off = table[pos // self.block_size], pos % self.block_size
            self.k[layer][blk, off] = self._encode(k[t], self.k_scale[layer])
            self.v[layer][blk, off] = self._encode(v[t], self.v_scale[layer])
        self._lengths[rid] = end
        return end

    def append_many(self, rid: str, ks: List[torch.Tensor],
                    vs: List[torch.Tensor]) -> int:
        """把各层同一批新 KV 一次性追加（所有层共享同一逻辑位置）。

        ks/vs 为每层的 ``[T, H, hd]``；长度必须一致，起点取序列当前长度。
        逐层分别调用 ``append`` 会把长度累加多次，故这里统一写一次长度。
        """
        if rid not in self._tables:
            raise KeyError(f"序列未分配: {rid}")
        if not ks:
            return self._lengths[rid]
        n = ks[0].permute(1, 0, 2).shape[0]
        for k in ks:
            if k.permute(1, 0, 2).shape[0] != n:
                raise ValueError("append_many 各层 token 数不一致")
        start = self._lengths[rid]
        end = start + n
        table = self._grow(rid, end)
        # [H,T,hd] -> [T,H,hd]：必须 permute，reshape 会按内存顺序错位
        ks = [k.permute(1, 0, 2).contiguous() for k in ks]
        vs = [v.permute(1, 0, 2).contiguous() for v in vs]
        for t in range(n):
            pos = start + t
            blk, off = table[pos // self.block_size], pos % self.block_size
            for layer in range(self.num_layers):
                self.k[layer][blk, off] = self._encode(ks[layer][t], self.k_scale[layer])
                self.v[layer][blk, off] = self._encode(vs[layer][t], self.v_scale[layer])
        self._lengths[rid] = end
        return end

    def gather(self, rid: str, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """按 block_table 取回该序列的有效 KV，形状 ``[L, H, hd]``。"""
        if rid not in self._tables:
            raise KeyError(f"序列未分配: {rid}")
        length = self._lengths[rid]
        if length == 0:
            shape = (0, self.num_heads, self.head_dim)
            return (torch.zeros(shape, dtype=torch.float32, device=self.device),
                    torch.zeros(shape, dtype=torch.float32, device=self.device))
        table = self._tables[rid]
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for pos in range(0, length, self.block_size):
            blk = table[pos // self.block_size]
            n = min(self.block_size, length - pos)
            ks.append(self._decode(self.k[layer][blk, :n], self.k_scale[layer]))
            vs.append(self._decode(self.v[layer][blk, :n], self.v_scale[layer]))
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0)

    # ------------------------------------------------------------ 查询

    def block_table(self, rid: str) -> List[int]:
        return list(self._tables.get(rid, []))

    def length(self, rid: str) -> int:
        return int(self._lengths.get(rid, 0))

    def set_scales(self, k_scale: torch.Tensor, v_scale: torch.Tensor) -> None:
        """标定 int8 量化 scale（k_scale / v_scale 形状 ``[L, H]``）。"""
        if self.dtype != torch.int8:
            raise ValueError("set_scales 仅在 dtype=torch.int8 时可用")
        self.k_scale.copy_(torch.as_tensor(k_scale, dtype=torch.float32))
        self.v_scale.copy_(torch.as_tensor(v_scale, dtype=torch.float32))

    def stats(self) -> dict:
        used = self.num_blocks - len(self._free)
        return {
            "num_blocks": self.num_blocks,
            "used_blocks": used,
            "free_blocks": len(self._free),
            "block_size": self.block_size,
            "capacity_tokens": self.num_blocks * self.block_size,
            "used_tokens": sum(self._lengths.values()),
            "sequences": len(self._tables),
            "allocations": self.allocations,
            "dtype": str(self.dtype).replace("torch.", ""),
        }

    def clear(self) -> None:
        for rid in list(self._tables):
            self.free(rid)


class PagedCacheList:
    """把 `PagedKVCache` 包装成模型可直接使用的 cache 列表。

    模型侧契约与连续 KV 一致：``caches[layer]`` 是含 ``k`` / ``v`` / ``len``
    （Llama 还需要 ``pos``）的 dict。区别是：

    - ``k`` / ``v`` 每步由 block_table gather 成连续视图（只读，不常驻）；
    - 模型在 ``paged=True`` 的 cache 上不写回连续副本，而是把本次新增的 KV
      放进 ``new_k`` / ``new_v``；``flush()`` 再统一追加进块池。

    这样 KV 真实存储只存在块池里，容量由 ``PagedKVCache.stats()`` 精确核算。
    gather 的拷贝代价换来了「块级分配/回收」与长上下文下的内存可核算性。
    """

    def __init__(self, pool: PagedKVCache, rid: str,
                 dtype: torch.dtype = torch.float32):
        if rid not in pool._tables:
            pool.allocate(rid, 0)
        self.pool = pool
        self.rid = rid
        self.dtype = dtype
        self._entries = [
            {"paged": True, "layer": i, "new_k": None, "new_v": None,
             "k": None, "v": None, "len": 0}
            for i in range(pool.num_layers)
        ]

    def __len__(self) -> int:
        return self.pool.num_layers

    def __getitem__(self, layer: int) -> dict:
        entry = self._entries[layer]
        length = self.pool.length(self.rid)
        k, v = self.pool.gather(self.rid, layer)
        # gather 返回 [L,H,hd]，模型 cache 契约是 [B,H,L,hd]
        entry["k"] = k.to(self.dtype).permute(1, 0, 2).unsqueeze(0)
        entry["v"] = v.to(self.dtype).permute(1, 0, 2).unsqueeze(0)
        entry["len"] = length
        entry["pos"] = torch.tensor([length], dtype=torch.long,
                                    device=self.pool.device)
        entry["new_k"] = entry["new_v"] = None
        return entry

    def flush(self) -> int:
        """把各层新增 KV 追加进块池，返回写后的长度（幂等；无新增则直接返回）。"""
        ks, vs = [], []
        for entry in self._entries:
            if entry["new_k"] is None:
                return self.pool.length(self.rid)
            ks.append(entry["new_k"][0])
            vs.append(entry["new_v"][0])
            entry["new_k"] = entry["new_v"] = None
        return self.pool.append_many(self.rid, ks, vs)

    def length(self) -> int:
        return self.pool.length(self.rid)
