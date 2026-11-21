"""把 torch 骨干包装成 AetherFlow 图模型，满足 ``model_base.CausalLM``。

宿主职责
--------
- **权重**：从 torch 参数摊平成 numpy（线性权重预转置），只做一次。
- **cache**：真实长度由 dict 里的 ``len`` 记录；喂进图之前按桶宽补零，尾部
  由加性 mask 屏蔽；图返回的新 cache 再裁回真实长度。裁剪保证显存/内存不随
  桶宽无限占用。
- **位置**：cos/sin 由模型自带的 ``RotaryEmbedding`` 算，与 torch 路径同源。

取舍
----
cache 以整段张量的形式进出图，是 AetherFlow「纯函数 IR、没有可变状态」的直接
后果：每一步都要把 cache 读进图、写出图。这一步的带宽是 O(KV)，对本期的
正确性目标可以接受；真要压掉它得让 IR 支持 KV 状态原地写（另立一期）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch

from ..helix import HelixLM, _rope_embed
from ..llama import LlamaLM
from ..lowbit import Int4WeightLinear, Int8WeightLinear, _WeightOnlyLinear
from .graph_helix import (HelixGraph, _unsupported, build_helix_graph,
                          flat_helix_weights, window_mask)
from .graph_llama import (LlamaGraph, build_llama_graph, causal_mask,
                          flat_weights, pad_cache)

_ONE = np.ones((1,), dtype=np.float32)


class AetherCausalLM:
    """AetherFlow 图后端上的因果 LM，接口与 torch 骨干一致。

    - ``LlamaLM``：整段 prefill 图（按 (B,S,KV) 分桶）+ 单 token step 图；
    - ``HelixLM``：只有 S=1 的 step 图（SSM 状态必须逐 token 递推），
      ``prefill`` 在这里逐 token 循环，对外结果与 torch 路径一致。
    """

    def __init__(self, model, bucket: int = 64):
        self.model = model
        self.bucket = max(1, int(bucket))
        self._backend = None

        if isinstance(model, LlamaLM):
            self.kind = "llama"
            if getattr(model.config, "qk_norm", False) or \
                    getattr(model.config, "sliding_window", None):
                raise NotImplementedError(
                    "AetherFlow 图后端暂不支持 qk_norm / sliding_window"
                    "（Qwen3 与滑动窗口模型请用 torch 后端）")
            self.cfg = model.config
            self.vocab_size = int(model.vocab_size)
            self.hidden_size = int(model.hidden_size)
            self.num_layers = int(model.num_layers)
            self.num_heads = int(model.num_heads)
            self.num_kv_heads = int(model.num_kv_heads)
            self.head_dim = int(model.head_dim)
            # INT8 走图内 linear_i8；INT4 由 flat_weights 反量化成 f32
            quant = any(isinstance(m, Int8WeightLinear)
                        for m in model.modules())
            self.quant = "int8" if quant else None
            self.weights = flat_weights(model, quant=self.quant)
            self._graphs: Dict[tuple, LlamaGraph] = {}
            return

        if isinstance(model, HelixLM):
            bad = _unsupported(model)
            if bad:
                raise NotImplementedError(
                    "AetherFlow 图后端暂不支持这些 Helix 附属结构：%s"
                    % "、".join(bad)
                )
            if any(isinstance(m, _WeightOnlyLinear) for m in model.modules()):
                raise NotImplementedError(
                    "Helix 图暂不支持低比特权重；请用 backend=torch 或先 "
                    "dequantize_model()"
                )
            self.kind = "helix"
            self.cfg = None
            blk = model.layers[0]
            self.vocab_size = int(model.out_head.out_features)
            self.hidden_size = int(blk.ln.weight.shape[0])
            self.num_layers = int(model.num_layers)
            self.num_heads = int(blk.n_heads)
            self.num_kv_heads = int(blk.kv_heads)
            self.head_dim = int(blk.head_dim)
            self.d_inner = int(blk.d_inner)
            self.d_state = int(blk.ssm.d_state)
            self.window = int(blk.window)
            self.rope_theta = float(blk.rope_theta)
            self.use_rope = bool(blk.use_rope)
            self.weights = flat_helix_weights(model)
            self._helix_graphs: Dict[int, HelixGraph] = {}
            return

        raise NotImplementedError(
            "AetherCausalLM 只支持 LlamaLM / HelixLM，得到 %s"
            % type(model).__name__
        )

    # ------------------------------------------------------------ 基础设施

    def eval(self):
        """引擎契约：图后端没有 dropout，切到 eval 只是同步底层 torch 模型。"""
        self.model.eval()
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    @property
    def backend(self):
        if self._backend is None:
            self._backend = self._resolve_backend()
        return self._backend

    def _resolve_backend(self):
        """按 CLOUMI_AETHER_BACKEND 选后端：reference（默认）/ auto / cuda / hip。

        - reference：numpy 参考实现，任何环境都能跑（默认，行为不变）；
        - auto：按 aetherflow 的优先级探测 CUDA → HIP，都不可用时回退 reference；
        - cuda / hip：显式指定，环境不具备时直接报错（不静默退回 CPU）。
        """
        import os

        from . import import_af

        af = import_af()
        name = os.environ.get("CLOUMI_AETHER_BACKEND", "reference").strip().lower()
        if name in ("", "reference"):
            return af.ReferenceBackend()
        if name == "auto":
            return af.get_backend(fallback=True)
        return af.get_backend(name, fallback=False)

    def _bucket_width(self, need: int) -> int:
        """把需要的 cache 宽度向上取到桶宽，并夹到 max_position。"""
        cap = int(self.cfg.max_position)
        if need > cap:
            raise ValueError(
                "序列长度 %d 超过 max_position=%d；请在 config 里调大上限"
                % (need, cap)
            )
        width = int(math.ceil(need / float(self.bucket))) * self.bucket
        return min(width, cap)

    def _graph(self, batch: int, seq: int, kv_len: int) -> LlamaGraph:
        key = (batch, seq, kv_len)
        spec = self._graphs.get(key)
        if spec is None:
            spec = build_llama_graph(self.cfg, batch=batch, seq=seq,
                                     kv_len=kv_len, quant=self.quant)
            missing = [n for n in spec.weight_names if n not in self.weights]
            if missing:
                raise RuntimeError("图需要但模型缺少权重: %s" % missing[:5])
            self._graphs[key] = spec
        return spec

    # ------------------------------------------------------------ 契约

    def create_cache(self, batch: int = 1, device=None, dtype=None) -> list:
        if self.kind == "helix":
            return [
                {"ssm": np.zeros((batch, self.d_inner, self.d_state), dtype=np.float32),
                 "k": np.zeros((batch, self.num_heads, self.window, self.head_dim),
                               dtype=np.float32),
                 "v": np.zeros((batch, self.num_heads, self.window, self.head_dim),
                               dtype=np.float32),
                 "pos": 0}
                for _ in range(self.num_layers)
            ]
        hd = self.head_dim
        hkv = self.num_kv_heads
        return [
            {"k": np.zeros((batch, hkv, 0, hd), dtype=np.float32),
             "v": np.zeros((batch, hkv, 0, hd), dtype=np.float32),
             "len": 0}
            for _ in range(self.num_layers)
        ]

    def _helix_graph(self, batch: int) -> HelixGraph:
        spec = self._helix_graphs.get(batch)
        if spec is None:
            spec = build_helix_graph(self.model, batch=batch)
            missing = [n for n in spec.weight_names if n not in self.weights]
            if missing:
                raise RuntimeError("图需要但模型缺少权重: %s" % missing[:5])
            self._helix_graphs[batch] = spec
        return spec

    def _run_helix(self, ids: np.ndarray, caches: list) -> np.ndarray:
        batch = int(ids.shape[0])
        spec = self._helix_graph(batch)
        pos = int(caches[0]["pos"])
        feed: Dict[str, np.ndarray] = {
            "ids": ids[:, 0].astype(np.int32),
            "mask": window_mask(pos, self.window),
            "one": _ONE,
        }
        if self.use_rope:
            with torch.no_grad():
                cos, sin = _rope_embed(torch.tensor([pos], dtype=torch.long),
                                       self.head_dim, self.rope_theta,
                                       dtype=torch.float32)
            feed["cos"] = cos.numpy().astype(np.float32)
            feed["sin"] = sin.numpy().astype(np.float32)
        for name in spec.weight_names:
            feed[name] = self.weights[name]
        for i, entry in enumerate(caches):
            feed["h%d" % i] = entry["ssm"]
            feed["k%d" % i] = entry["k"]
            feed["v%d" % i] = entry["v"]

        out = self.backend.execute(spec.graph, feed)

        for i, entry in enumerate(caches):
            entry["ssm"] = np.ascontiguousarray(out["h%d_out" % i])
            entry["k"] = np.ascontiguousarray(out["k%d_out" % i])
            entry["v"] = np.ascontiguousarray(out["v%d_out" % i])
            entry["pos"] = pos + 1
        return out["logits"]

    def _run(self, ids: np.ndarray, caches: list) -> np.ndarray:
        if self.kind == "helix":
            return self._run_helix(ids, caches)
        batch, seq = ids.shape
        pos0 = int(caches[0].get("len", 0)) if caches else 0
        kv_len = self._bucket_width(pos0 + seq)
        spec = self._graph(batch, seq, kv_len)

        pos = torch.arange(pos0, pos0 + seq, dtype=torch.long)
        with torch.no_grad():
            cos, sin = self.model.rotary(pos)

        feed: Dict[str, np.ndarray] = {
            "ids": ids.astype(np.int32),
            "cos": cos.numpy().astype(np.float32),
            "sin": sin.numpy().astype(np.float32),
            "mask": causal_mask(seq, kv_len, pos0),
        }
        feed.update(self.weights)
        # 图里的 cache 输入只有「历史」段，宽度 KV-S；本次新增的 k/v 由图输出
        hist = kv_len - seq
        for i, entry in enumerate(caches):
            k, v = pad_cache(entry, hist)
            feed["k%d" % i] = k
            feed["v%d" % i] = v

        out = self.backend.execute(spec.graph, feed)

        total = pos0 + seq
        for i, entry in enumerate(caches):
            # 图输出是 [零pad, 真实历史, 本次新增]，真实数据在末尾，裁回真实长度
            entry["k"] = np.ascontiguousarray(out["k%d_out" % i][:, :, kv_len - total:])
            entry["v"] = np.ascontiguousarray(out["v%d_out" % i][:, :, kv_len - total:])
            entry["len"] = total
        return out["logits"]

    def prefill(self, ids: torch.Tensor, caches: list) -> torch.Tensor:
        arr = ids.detach().to("cpu", dtype=torch.long).numpy()
        if arr.ndim != 2:
            raise ValueError("prefill 需要 ids 形状 [B,S]，收到 %s" % (arr.shape,))
        if self.kind == "helix":
            # SSM 状态只能逐 token 递推：这里没有整段图，循环 step 结果与 torch 一致
            if arr.shape[1] == 0:
                raise ValueError("prefill 需要至少 1 个 token")
            logits = None
            for t in range(arr.shape[1]):
                logits = self._run_helix(arr[:, t:t + 1], caches)
            return torch.from_numpy(logits)
        return torch.from_numpy(self._run(arr, caches))

    def step(self, tok: torch.Tensor, caches: list) -> torch.Tensor:
        arr = tok.detach().to("cpu", dtype=torch.long).numpy()
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim != 2 or arr.shape[1] != 1:
            raise ValueError("step 需要 [B] 或 [B,1]，收到 %s" % (arr.shape,))
        return torch.from_numpy(self._run(arr, caches))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """全量前向。图只出末位置 logits，这里逐 token 累积成 [B,T,V]。"""
        arr = ids.detach().to("cpu", dtype=torch.long).numpy()
        if arr.ndim != 2:
            raise ValueError("forward 需要 ids 形状 [B,T]，收到 %s" % (arr.shape,))
        caches = self.create_cache(batch=arr.shape[0])
        outs = []
        for t in range(arr.shape[1]):
            outs.append(self._run(arr[:, t:t + 1], caches))
        return torch.from_numpy(np.stack(outs, axis=1))
