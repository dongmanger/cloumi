"""推理引擎：cache 契约 + 预填充 + 增量生成（含流式）。

与 Nucleus 训练的数学契约保持一致：单 token 递推必须与全量前向逐 token 对齐。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import torch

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


class Session:
    """一次对话的状态：每层 SSM 状态 + 窗口 KV（由模型 create_cache 建立）。"""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.caches = model.create_cache(batch=1, device=device)
        self.pos = 0

    def step(self, token: int) -> torch.Tensor:
        tok = torch.tensor([token], dtype=torch.long, device=self.device)
        self.pos += 1
        return self.model.step(tok, self.caches)


class InferenceEngine:
    """持有模型与词表，按请求创建 Session 完成生成。"""

    def __init__(self, model, vocab, device: str = "cpu",
                 vocab_size: Optional[int] = None):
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
        self.model.eval()

    # ------------------------------------------------------------ 基础

    def encode(self, text: str) -> list[int]:
        return [t for t in self.vocab.encode(text) if 0 < t < self.vocab_size]

    def decode(self, ids) -> str:
        return self.vocab.decode(list(ids))

    def new_session(self) -> Session:
        return Session(self.model, self.device)

    def prefill(self, session: Session, ids: list[int]) -> torch.Tensor:
        """喂入 [SOS] + ids，返回最后一个位置的 logits [V]。"""
        logits = None
        for t in [SOS] + ids:
            logits = session.step(t)
        if logits is None:
            logits = session.step(SOS)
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
    def _stream(self, prompt: str, cfg: Optional[SamplingConfig],
                return_steps: bool) -> Iterator:
        cfg = (cfg or SamplingConfig()).normalized()
        if cfg.seed is not None:
            torch.manual_seed(int(cfg.seed))
        sampler = Sampler(cfg, self.vocab, self.vocab_size)

        ids = self.encode(prompt)
        session = self.new_session()

        t0 = time.perf_counter()
        ttft = 0.0
        logits = self.prefill(session, ids)

        gen: list[int] = []
        steps: list[dict] = []
        text = ""
        prev = ""

        # 强制前缀：直接喂入并计入生成结果（不经过采样）
        if cfg.force_prefix:
            for t in self.encode(cfg.force_prefix):
                gen.append(t)
                logits = session.step(t)[0]

        for _ in range(cfg.max_tokens):
            tok = sampler.logits_to_token(logits, gen)

            # 特殊 token 防御：PAD/UNK/SOS/越界就地屏蔽后重采样，不能只 continue
            # （否则 logits 不变会死循环）。EOS 是合法终止符，必须直接放行，
            # 否则模型每一处想停的推断都会被改写成继续生成。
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
                break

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

            logits = session.step(tok)[0]

        total_ms = (time.perf_counter() - t0) * 1000.0
        n_out = len(gen)
        if ttft == 0.0:
            ttft = total_ms
        result = GenerationResult(
            text=prev,
            prompt_tokens=len(ids),
            completion_tokens=n_out,
            ttft_ms=round(ttft, 2),
            total_ms=round(total_ms, 2),
            tokens_per_s=round(n_out / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0,
            steps=steps,
        )
        yield {"__result__": result}

    # ------------------------------------------------------------ 基准

    @torch.no_grad()
    def bench(self, prompt: str = "你好", max_tokens: int = 64,
              repeats: int = 3) -> dict:
        """粗粒度性能基准：TTFT / 生成速度（不含预热的第一轮）。"""
        cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0,
                             ban_leading_punct=False, max_tokens=max_tokens)
        self.generate("预热", cfg)
        runs = []
        for _ in range(repeats):
            r = self.generate(prompt, cfg)
            runs.append({"ttft_ms": r.ttft_ms, "total_ms": r.total_ms,
                         "tokens_per_s": r.tokens_per_s,
                         "completion_tokens": r.completion_tokens})
        return {
            "runs": runs,
            "avg_tokens_per_s": round(
                sum(r["tokens_per_s"] for r in runs) / max(1, len(runs)), 2),
        }
