"""统一采样器：全框架唯一的 token 选择实现。

替代 Nucleus 中三份已漂移的实现（train.generate / train.generate_incremental /
serve_openai.generate_stream）。所有解码路径都必须经过这里。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import torch

# 特殊 token（与 ChineseVocab / ByteVocab / BPEVocab 对齐）
PAD, UNK, SOS, EOS = 0, 1, 2, 3

# 禁止作为回答开头的标点（避免「！你好」「，首都」这类开头污染）
PUNCT_CHARS = "。，！？、：；…～—（）【】《》「」『』…——\u201c\u201d\u2018\u2019"


def punct_ids(vocab) -> set[int]:
    """词表中标点字符的 token id 集合（词表无 char2idx 时返回空集）。"""
    char2idx = getattr(vocab, "char2idx", None)
    if not char2idx:
        return set()
    ids = set()
    for c in PUNCT_CHARS:
        i = char2idx.get(c)
        if i is not None:
            ids.add(i)
    return ids


@dataclass
class SamplingConfig:
    """解码参数。默认值与 Nucleus 的 generate_incremental 保持一致。"""

    temperature: float = 0.6          # <=0 表示贪心
    top_k: int = 0                    # 0 = 关闭（C 内核默认 40）
    min_p: float = 0.05               # 0 = 关闭
    rep_penalty: float = 1.5          # 1.0 = 关闭
    ban_leading_punct: bool = True    # 首 token 禁标点
    min_gen: int = 0                  # 前 N 个 token 禁止 EOS
    force_prefix: str = ""            # 强制前缀（RAG 等分布外输入兜底）
    max_tokens: int = 128
    seed: Optional[int] = None

    def normalized(self) -> "SamplingConfig":
        return SamplingConfig(
            temperature=float(self.temperature),
            top_k=max(0, int(self.top_k)),
            min_p=max(0.0, float(self.min_p)),
            rep_penalty=float(self.rep_penalty),
            ban_leading_punct=bool(self.ban_leading_punct),
            min_gen=max(0, int(self.min_gen)),
            force_prefix=self.force_prefix or "",
            max_tokens=max(1, int(self.max_tokens)),
            seed=self.seed,
        )


class Sampler:
    """有状态的采样器：持有配置与词表标点集，按步选择 token。"""

    def __init__(self, cfg: SamplingConfig, vocab, vocab_size: int):
        self.cfg = cfg.normalized()
        self.vocab_size = int(vocab_size)
        self.punct = punct_ids(vocab) if self.cfg.ban_leading_punct else set()
        self.blocked = set(self.punct)

    # ------------------------------------------------------------ 核心

    def logits_to_token(self, logits: torch.Tensor, gen: Sequence[int]) -> int:
        """logits [V] -> 下一个 token id。gen 为已生成的 token（含 force_prefix）。"""
        cfg = self.cfg
        l = logits.detach().float().clone()
        v = l.numel()

        # 1) 基础屏蔽：PAD/UNK/SOS 不可作为可见输出；EOS 由 min_gen 控制
        l[PAD] = -float("inf")
        l[UNK] = -float("inf")
        l[SOS] = -float("inf")
        if cfg.min_gen and len(gen) < cfg.min_gen:
            l[EOS] = -float("inf")
        if len(gen) == 0 and self.punct:
            l[list(self.punct)] = -float("inf")

        # 2) 重复惩罚：正负两侧分别处理，避免「负数乘系数反而升概率」
        if cfg.rep_penalty and cfg.rep_penalty != 1.0:
            for t in set(gen):
                if 0 <= t < v:
                    l[t] = l[t] * cfg.rep_penalty if l[t] < 0 else l[t] / cfg.rep_penalty

        # 3) 贪心
        if cfg.temperature <= 0:
            return int(l.argmax().item())

        probs = torch.softmax(l / cfg.temperature, dim=-1)

        # 4) top-k（可选）
        if cfg.top_k and cfg.top_k < v:
            kth = torch.topk(probs, cfg.top_k).values[-1]
            probs = probs.masked_fill(probs < kth, 0.0)

        # 5) min-p：阈值随模型置信度缩放
        if cfg.min_p and cfg.min_p > 0:
            threshold = probs.max() * cfg.min_p
            probs = probs.masked_fill(probs < threshold, 0.0)

        total = probs.sum()
        if not torch.isfinite(total) or total <= 0:
            return int(l.argmax().item())
        probs = probs / total
        return int(torch.multinomial(probs, 1).item())

    def is_special(self, tok: int) -> bool:
        return tok < 4 or tok >= self.vocab_size
