"""核心验收：增量解码必须与全量前向逐 token 对齐。"""

import torch
from torch.testing import assert_close

from cloumi_infer.helix import HelixLM
from cloumi_infer.sampling import EOS, PAD, SOS, Sampler, SamplingConfig


def _model(**kw):
    torch.manual_seed(0)
    args = dict(vocab_size=64, embed=32, num_layers=2, max_seq=16,
                d_state=8, window=8, n_heads=2, dropout=0.0)
    args.update(kw)
    m = HelixLM(**args)
    m.eval()
    return m


def test_incremental_matches_full_forward():
    m = _model()
    ids = [5, 6, 7, 8, 9]
    seq = [SOS] + ids
    with torch.no_grad():
        full = m(torch.tensor([seq]))[0]          # [T, V]
        caches = m.create_cache(batch=1, device="cpu")
        inc = []
        for t in seq:
            inc.append(m.step(torch.tensor([t]), caches)[0])
        inc = torch.stack(inc)
    assert_close(inc, full, atol=1e-5, rtol=1e-4)


def test_greedy_is_deterministic():
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0, ban_leading_punct=False)
    logits = torch.tensor([0.0, 9.0, 1.0, 2.0, 3.0, 8.0])
    s = Sampler(cfg, None, vocab_size=logits.numel())
    assert s.logits_to_token(logits, []) == 5
    assert s.logits_to_token(logits, [5]) == 5


def test_special_tokens_never_selected():
    cfg = SamplingConfig(temperature=1.0, rep_penalty=1.0, min_p=0.0)
    logits = torch.tensor([100.0, 100.0, 100.0, -100.0, 0.1, 0.2])
    s = Sampler(cfg, None, vocab_size=6)
    for _ in range(50):
        tok = s.logits_to_token(logits, [])
        assert tok in (4, 5)  # PAD/UNK/SOS 绝不出现


def test_min_gen_blocks_eos():
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0, min_gen=3,
                         ban_leading_punct=False)
    logits = torch.tensor([0.0, 0.0, 0.0, 9.0, 0.5])
    s = Sampler(cfg, None, vocab_size=5)
    assert s.logits_to_token(logits, []) != EOS
    assert s.logits_to_token(logits, [4, 4, 4]) == EOS


def test_rep_penalty_lowers_repeat_probability():
    logits = torch.tensor([0.0, 0.0, 0.0, 0.0, 5.0, 4.9])
    greedy = Sampler(SamplingConfig(temperature=0.0, rep_penalty=1.0,
                                    ban_leading_punct=False), None, 6)
    assert greedy.logits_to_token(logits, []) == 4
    penalized = Sampler(SamplingConfig(temperature=0.0, rep_penalty=4.0,
                                       ban_leading_punct=False), None, 6)
    assert penalized.logits_to_token(logits, [4]) == 5


class _FixedLogitsModel:
    """假模型：每步都返回固定 logits，用于验证引擎的终止/重采样路径。"""

    def __init__(self, vocab_size, scores):
        self.vocab_size = vocab_size
        self.scores = dict(scores)

    def eval(self):
        return self

    def create_cache(self, batch=1, device="cpu"):
        return {}

    def step(self, tok, caches):
        logits = torch.zeros(1, self.vocab_size)
        for k, v in self.scores.items():
            logits[0, k] = v
        return logits


def test_engine_stops_at_eos():
    """模型想停时必须立刻停：EOS 不能被特殊 token 防御改写成继续生成。"""
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_FixedLogitsModel(16, {EOS: 9.0}), None, "cpu")
    r = eng.generate("hi", SamplingConfig(temperature=0.0, rep_penalty=1.0,
                                          ban_leading_punct=False, max_tokens=8))
    assert r.completion_tokens == 0
    assert r.text == ""


def test_engine_resamples_unk():
    """UNK 不可作为可见输出：屏蔽后重采样，而不是像 Nucleus 那样原地空转。"""
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_FixedLogitsModel(16, {PAD: 9.0, 1: 8.0, 5: 1.0}), None, "cpu")
    r = eng.generate("hi", SamplingConfig(temperature=0.0, rep_penalty=1.0,
                                          ban_leading_punct=False, max_tokens=3),
                     return_steps=True)
    assert len(r.steps) == 3
    assert all(s["tok"] == 5 for s in r.steps)
