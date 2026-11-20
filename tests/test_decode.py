"""解码附属物（SilentDash / EarlyRise）验收。

核心不变量：投机采样只改变「谁来提议 token」，不改变目标模型的输出分布——
贪心模式下必须与标准解码逐 token 相同。
"""

import torch

from cloumi_infer.decode import DECODE_MODES
from cloumi_infer.sampling import EOS, PAD, SOS, UNK, Sampler, SamplingConfig


class _TableModel:
    """每个位置都返回同一组 logits 的假主模型（支持全量前向与早退）。"""

    def __init__(self, vocab_size, scores, early_scores=None):
        self.vocab_size = vocab_size
        self.max_seq = 64
        self.scores = dict(scores)
        self.early_scores = dict(early_scores or {})
        self.early_exit_set = [0] if early_scores is not None else []
        self._p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._p

    def eval(self):
        return self

    def create_cache(self, batch=1, device="cpu"):
        return {}

    def _logits(self, scores, n):
        out = torch.zeros(n, self.vocab_size)
        for k, v in scores.items():
            out[:, k] = v
        return out

    def __call__(self, x):
        return self._logits(self.scores, x.shape[1]).unsqueeze(0)

    def step(self, tok, caches):
        return self._logits(self.scores, 1)

    def step_with_exits(self, tok, caches):
        final = self._logits(self.scores, 1)
        exits = [self._logits(self.early_scores or self.scores, 1)]
        return final, exits


class _FakeDraft:
    """草稿：每位置返回固定 logits 的查表模型。"""

    def __init__(self, vocab_size, scores):
        self.vocab_size = vocab_size
        self.scores = dict(scores)

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, x):
        out = torch.zeros(x.shape[0], x.shape[1], self.vocab_size)
        for k, v in self.scores.items():
            out[:, :, k] = v
        return out


def _cfg(**kw):
    base = dict(temperature=0.0, rep_penalty=1.0, ban_leading_punct=False,
                max_tokens=7)
    base.update(kw)
    return SamplingConfig(**base)


def test_modes_declared():
    assert DECODE_MODES == ("standard", "silent-dash", "early-rise")


def test_distribution_is_normalized_and_masks_specials():
    cfg = SamplingConfig(temperature=1.0, rep_penalty=1.0, min_p=0.0)
    s = Sampler(cfg, None, vocab_size=6)
    logits = torch.tensor([100.0, 100.0, 100.0, 0.0, 1.0, 2.0])
    probs = s.distribution(logits, [])
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert float(probs[PAD]) == 0.0 and float(probs[UNK]) == 0.0
    assert float(probs[SOS]) == 0.0


def test_greedy_distribution_is_one_hot():
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0, ban_leading_punct=False)
    s = Sampler(cfg, None, vocab_size=6)
    probs = s.distribution(torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 5.0]), [])
    assert int(probs.argmax()) == 5
    assert float(probs[5]) == 1.0


def test_silent_dash_greedy_matches_standard():
    """草稿完全正确时，投机采样结果必须与标准贪心逐 token 一致。"""
    from cloumi_infer.engine import InferenceEngine

    scores = {5: 9.0}
    base_eng = InferenceEngine(_TableModel(16, scores), None, "cpu")
    base = base_eng.generate("hi", _cfg(), return_steps=True)

    dash_eng = InferenceEngine(_TableModel(16, scores), None, "cpu",
                               draft=_FakeDraft(16, {5: 9.0}))
    dash = dash_eng.generate("hi", _cfg(decode_mode="silent-dash", gamma=4),
                             return_steps=True)

    assert [s["tok"] for s in dash.steps] == [s["tok"] for s in base.steps]
    assert dash.decode_mode == "silent-dash"
    assert dash.decode_stats["accepted"] > 0


def test_silent_dash_bad_draft_still_correct():
    """草稿全错时输出仍与目标模型一致（拒绝后回落到 p 的 argmax）。"""
    from cloumi_infer.engine import InferenceEngine

    scores = {5: 9.0}
    base = InferenceEngine(_TableModel(16, scores), None, "cpu").generate(
        "hi", _cfg(), return_steps=True)
    bad = InferenceEngine(_TableModel(16, scores), None, "cpu",
                          draft=_FakeDraft(16, {6: 9.0})).generate(
        "hi", _cfg(decode_mode="silent-dash", gamma=2), return_steps=True)

    assert [s["tok"] for s in bad.steps] == [s["tok"] for s in base.steps]
    assert bad.decode_stats["accepted"] == 0
    assert bad.decode_stats["target_steps"] > 0


def test_early_rise_uses_early_head():
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_TableModel(16, {5: 9.0}, early_scores={5: 9.0}),
                          None, "cpu")
    r = eng.generate("hi", _cfg(decode_mode="early-rise", temperature=0.6,
                                max_tokens=5), return_steps=True)
    assert [s["tok"] for s in r.steps] == [5] * 5
    assert r.decode_stats == {"early": 5, "final": 0}
    assert r.decode_mode == "early-rise"


def test_early_rise_requires_exit_heads():
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_TableModel(16, {5: 9.0}), None, "cpu")
    try:
        eng.generate("hi", _cfg(decode_mode="early-rise", max_tokens=2))
    except ValueError as e:
        assert "EarlyRise" in str(e)
    else:
        raise AssertionError("缺少早退头时应报错")


def test_silent_dash_requires_draft():
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_TableModel(16, {5: 9.0}), None, "cpu")
    try:
        eng.generate("hi", _cfg(decode_mode="silent-dash", max_tokens=2))
    except ValueError as e:
        assert "草稿" in str(e)
    else:
        raise AssertionError("缺少草稿模型时应报错")
