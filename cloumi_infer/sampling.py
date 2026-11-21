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
    # ---- 解码附属物（Helix 专属） ----
    decode_mode: str = "standard"     # standard | silent-dash | early-rise
    gamma: int = 4                    # silent-dash：每轮草稿 propose 的 token 数
    early_threshold: float = 0.9      # early-rise：早退层置信度阈值
    # ---- 约束解码（Kernifer 协议层用） ----
    # None = 不约束；给定序列时只允许这些 id 被采样（与基础屏蔽取交集）
    allowed_ids: Optional[Sequence[int]] = None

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
            decode_mode=self.decode_mode or "standard",
            gamma=max(1, int(self.gamma)),
            early_threshold=float(self.early_threshold),
            allowed_ids=(None if self.allowed_ids is None
                         else tuple(int(t) for t in self.allowed_ids)),
        )


class Sampler:
    """有状态的采样器：持有配置与词表标点集，按步选择 token。"""

    def __init__(self, cfg: SamplingConfig, vocab, vocab_size: int):
        self.cfg = cfg.normalized()
        self.vocab_size = int(vocab_size)
        self.punct = punct_ids(vocab) if self.cfg.ban_leading_punct else set()
        self.blocked = set(self.punct)

    # ------------------------------------------------------------ 核心

    def distribution(self, logits: torch.Tensor, gen: Sequence[int]) -> torch.Tensor:
        """logits [V] -> 归一化概率分布 [V]（已应用全部屏蔽/惩罚/温度/top-k/min-p）。

        投机采样（SilentDash）需要显式的 p/q 分布而非单个 token，故把分布计算
        抽出来作为唯一实现；logits_to_token 只是它的采样封装。
        贪心模式（temperature<=0）返回 argmax 的 one-hot，便于统一做接受/拒绝。
        """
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

        # 2.5) 约束解码白名单（Kernifer）：只与「基础屏蔽后仍可用」的 id 取交集。
        # 白名单不能解锁 PAD/UNK/SOS/min_gen 内的 EOS；若交集为空则忽略白名单，
        # 否则会把被屏蔽的 id 当成唯一候选输出。
        allow = None
        if cfg.allowed_ids is not None:
            cand = [int(t) for t in cfg.allowed_ids
                    if 0 <= int(t) < v and torch.isfinite(l[int(t)])]
            if cand:
                keep = torch.zeros(v, dtype=torch.bool, device=l.device)
                keep[cand] = True
                l = l.masked_fill(~keep, -float("inf"))
                allow = cand

        # 3) 贪心：one-hot（后续 top-k/min-p 对 one-hot 无影响）
        if cfg.temperature <= 0:
            probs = torch.zeros_like(l)
            best = int(l.argmax().item())
            if not torch.isfinite(l[best]) and allow:
                best = allow[0]
            probs[best] = 1.0
            return probs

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
            probs = torch.zeros_like(l)
            probs[int(l.argmax().item())] = 1.0
            return probs
        return probs / total

    def _draw(self, probs: torch.Tensor, generator=None) -> int:
        if self.cfg.temperature <= 0:
            return int(probs.argmax().item())
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def logits_to_token(self, logits: torch.Tensor, gen: Sequence[int]) -> int:
        """logits [V] -> 下一个 token id。gen 为已生成的 token（含 force_prefix）。"""
        return self._draw(self.distribution(logits, gen))

    def safe_token(self, logits: torch.Tensor, gen: Sequence[int],
                   generator=None) -> int:
        """采样并把 PAD/UNK/SOS/越界 token 就地屏蔽后重采（最多 8 次）。

        单条解码与连续批处理共用这一份防御，避免两条路径规则漂移。
        EOS 是合法终止符，必须直接放行。
        """
        tok = self._draw(self.distribution(logits, gen), generator)
        retry = 0
        while tok != EOS and (tok < 4 or tok >= self.vocab_size):
            if 0 <= tok < logits.numel():
                logits[tok] = -float("inf")
            tok = self._draw(self.distribution(logits, gen), generator)
            retry += 1
            if retry >= 8:
                tok = EOS
                break
        return tok

    # ---------------------------------------------------- 批处理（[B,V]）

    def distribution_batch(self, logits: torch.Tensor,
                           gens: Sequence[Sequence[int]]) -> torch.Tensor:
        """logits [B,V] -> 每行归一化分布 [B,V]。

        逐行复用 distribution，保证批处理与单序列的解码规则逐位一致。
        """
        if logits.dim() != 2:
            raise ValueError(f"distribution_batch 需要 logits 形状 [B,V]，收到 {tuple(logits.shape)}")
        if len(gens) != logits.shape[0]:
            raise ValueError(f"gens 长度 {len(gens)} 与 batch {logits.shape[0]} 不一致")
        rows = [self.distribution(logits[i], gens[i]) for i in range(logits.shape[0])]
        return torch.stack(rows, dim=0)

    def logits_to_tokens(self, logits: torch.Tensor,
                         gens: Sequence[Sequence[int]]) -> torch.Tensor:
        """logits [B,V] -> 每行一个 token id（LongTensor [B]）。"""
        probs = self.distribution_batch(logits, gens)
        if self.cfg.temperature <= 0:
            return probs.argmax(dim=-1)
        return torch.multinomial(probs, 1).squeeze(1)

    def is_special(self, tok: int) -> bool:
        return tok < 4 or tok >= self.vocab_size
