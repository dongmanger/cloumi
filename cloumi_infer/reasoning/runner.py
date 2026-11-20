"""Kernifer 运行器：调引擎生成协议轨迹，再回放成状态机。

推理框架只负责「把模型的协议标记文本变成可执行的状态机」；训练相关的
轨迹生成/拒绝采样不在这里（见 Kernifer/DESIGN.md 的训练三阶段）。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

from ..engine import GenerationResult, InferenceEngine
from ..sampling import SamplingConfig
from .protocol import KerniferVocab, ReplayResult, replay


def ensure_kernifer_vocab(loaded, extra_chars=()):
    """把 LoadedModel 的词表包装成 KerniferVocab，并检查输出头装得下标记。

    45M Pro 这类带协议标记的 ckpt 训练时就扩了 out_head；普通 ckpt 的词表
    只有 base 大小，直接启用协议会得到越界 id，故在加载期报错而不是生成期。
    """
    vocab = KerniferVocab(loaded.vocab, extra_chars=extra_chars)
    head = getattr(loaded.model, "out_head", None)
    dim = int(getattr(head, "out_features", 0) or loaded.vocab_size)
    if vocab.size() > dim:
        raise ValueError(
            f"该 checkpoint 输出头只有 {dim} 维，装不下 Kernifer 标记"
            f"（需要 {vocab.size()}）：请使用训练过协议标记的权重"
            f"（如 45M-Pro），或在训练侧扩词表后重新导出")
    return vocab


def marker_whitelist(vocab, extra_ids=(), with_eos=True):
    """约束解码白名单：控制标记 + 调用方补的 id（如数字/运算符）+ EOS。

    只在「该打标记」的位置使用；正文位置应传 None 放开约束。
    """
    from ..sampling import EOS
    ids = set(vocab.marker_ids())
    ids.update(int(t) for t in extra_ids)
    if with_eos:
        ids.add(EOS)
    return sorted(ids)


def with_whitelist(cfg: Optional[SamplingConfig], allowed_ids) -> SamplingConfig:
    """复制配置并挂上白名单（不改原对象）。"""
    return replace(cfg or SamplingConfig(), allowed_ids=tuple(allowed_ids))


class KerniferRunner:
    """一条轨迹 = 一次引擎生成 + 一次状态机回放。"""

    def __init__(self, engine: InferenceEngine, answer_delta: float = 0.1,
                 vocab=None):
        self.engine = engine
        self.answer_delta = float(answer_delta)
        self.vocab = vocab or getattr(engine, "vocab", None)

    # ------------------------------------------------------------ 回放
    def run(self, text: str) -> ReplayResult:
        """回放已有轨迹（不调模型，便于离线审计）。"""
        return replay(text, answer_delta=self.answer_delta)

    # ------------------------------------------------------------ 生成
    def generate(self, prompt: str, cfg: Optional[SamplingConfig] = None,
                 **kwargs) -> GenerationResult:
        return self.engine.generate(prompt, cfg, **kwargs)

    def generate_and_run(self, prompt: str,
                         cfg: Optional[SamplingConfig] = None,
                         **kwargs):
        """生成轨迹并回放，返回 (GenerationResult, ReplayResult)。"""
        result = self.generate(prompt, cfg, **kwargs)
        return result, self.run(result.text)

    # ------------------------------------------------------------ 约束
    def whitelist(self, extra_ids=(), with_eos=True):
        if self.vocab is None:
            raise ValueError("未绑定词表：请传入 KerniferVocab 或让它挂在 engine 上")
        return marker_whitelist(self.vocab, extra_ids, with_eos)

    def constrained_cfg(self, cfg=None, extra_ids=(), with_eos=True):
        return with_whitelist(cfg, self.whitelist(extra_ids, with_eos))
