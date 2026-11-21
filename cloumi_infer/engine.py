"""推理引擎：cache 契约 + 预填充 + 增量生成（含流式）。

与 Nucleus 训练的数学契约保持一致：单 token 递推必须与全量前向逐 token 对齐。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import torch

from .decode import early_rise_stream, silent_dash_stream
from .model_base import prefill_logits
from .sampling import EOS, PAD, SOS, Sampler, SamplingConfig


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


class Session:
    """一次对话的状态：每层 SSM 状态 + 窗口 KV（由模型 create_cache 建立）。"""

    def __init__(self, model, device, batch: int = 1):
        self.model = model
        self.device = device
        self.batch = int(batch)
        self.caches = model.create_cache(batch=self.batch, device=device)
        self.pos = 0

    def step(self, token) -> torch.Tensor:
        """token 为 int / [B] / [B,1]；返回 logits [B, vocab]。"""
        if isinstance(token, torch.Tensor):
            tok = token.to(dtype=torch.long, device=self.device)
        else:
            tok = torch.tensor([token], dtype=torch.long, device=self.device)
        if tok.dim() == 0:
            tok = tok.unsqueeze(0)
        self.pos += tok.shape[0]
        return self.model.step(tok, self.caches)


class InferenceEngine:
    """持有模型与词表，按请求创建 Session 完成生成。"""

    def __init__(self, model, vocab, device: str = "cpu",
                 vocab_size: Optional[int] = None, draft=None):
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

    # ------------------------------------------------------------ 基础

    def encode(self, text: str) -> list[int]:
        return [t for t in self.vocab.encode(text) if 0 < t < self.vocab_size]

    def decode(self, ids) -> str:
        return self.vocab.decode(list(ids))

    def new_session(self, batch: int = 1) -> Session:
        return Session(self.model, self.device, batch=batch)

    def prefill(self, session: Session, ids: list[int]) -> torch.Tensor:
        """喂入 [SOS] + ids，返回最后一个位置的 logits [V]。

        模型自带 prefill（如 LlamaLM）时一次前向算完；否则回退逐 token step
        （Helix 的 SSM 状态无法从全量前向导出，只能递推）。
        """
        tokens = [SOS] + list(ids)
        tok = torch.tensor([tokens], dtype=torch.long, device=self.device)
        logits = prefill_logits(self.model, tok, session.caches)
        session.pos += tok.shape[1]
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
        """标准解码：增量 Session 逐 token 选择。"""
        session = self.new_session()
        logits = self.prefill(session, prompt_ids)
        gen = list(init_gen)
        for _ in range(cfg.max_tokens):
            tok = sampler.logits_to_token(logits, gen)

            # 特殊 token 防御：PAD/UNK/SOS/越界就地屏蔽后重采样，不能只 continue
            # （否则 logits 不变会死循环）。EOS 是合法终止符，必须直接放行。
            retry = 0
            while tok != EOS and (tok < 4 or tok >= self.vocab_size):
                if 0 <= tok < logits.numel():
                    logits[tok] = -float("inf")
                tok = sampler.logits_to_token(logits, gen)
                retry += 1
                if retry >= 8:
                    tok = EOS
                    break

            if tok == EOS:
                return

            gen.append(tok)
            yield tok
            logits = session.step(tok)[0]

    @torch.no_grad()
    def _stream(self, prompt: str, cfg: Optional[SamplingConfig],
                return_steps: bool) -> Iterator:
        cfg = (cfg or SamplingConfig()).normalized()
        if cfg.seed is not None:
            torch.manual_seed(int(cfg.seed))
        sampler = Sampler(cfg, self.vocab, self.vocab_size)

        ids = self.encode(prompt)
        prefix = self.encode(cfg.force_prefix) if cfg.force_prefix else []
        prompt_ids = [SOS] + ids + prefix

        # 强制前缀已作为条件喂入，同时计入生成结果（不经过采样）
        gen: list[int] = list(prefix)
        steps: list[dict] = []
        prev = ""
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
            now = self.decode(gen)
            delta = now[len(prev):]
            prev = now
            if delta:
                if ttft == 0.0:
                    ttft = (time.perf_counter() - t0) * 1000.0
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
            text=prev,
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

    # ------------------------------------------------------------ 基准

    @torch.no_grad()
    def bench(self, prompt: str = "你好", max_tokens: int = 64,
              repeats: int = 3, decode_mode: str = "standard",
              gamma: int = 4, early_threshold: float = 0.9) -> dict:
        """粗粒度性能基准：TTFT / 生成速度（不含预热的第一轮）。"""
        cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0,
                             ban_leading_punct=False, max_tokens=max_tokens,
                             decode_mode=decode_mode, gamma=gamma,
                             early_threshold=early_threshold)
        self.generate("预热", cfg)
        runs = []
        for _ in range(repeats):
            r = self.generate(prompt, cfg)
            runs.append({"ttft_ms": r.ttft_ms, "total_ms": r.total_ms,
                         "tokens_per_s": r.tokens_per_s,
                         "completion_tokens": r.completion_tokens,
                         "decode_mode": r.decode_mode,
                         "decode_stats": r.decode_stats})
        return {
            "runs": runs,
            "avg_tokens_per_s": round(
                sum(r["tokens_per_s"] for r in runs) / max(1, len(runs)), 2),
        }
