"""多副本 + 前缀哈希路由：亲和性、输出一致、批处理分组、统计聚合。"""

import torch

from cloumi_infer.helix import HelixLM
from cloumi_infer.router import ReplicaPool, build_replicas
from cloumi_infer.sampling import SamplingConfig
from cloumi_infer.tokenizer import ByteVocab

_VOCAB = 260
_ARGS = dict(vocab_size=_VOCAB, embed=16, num_layers=2, max_seq=64,
             dropout=0.0, d_state=4, window=4, n_heads=2)


def _pool(replicas=2, route_tokens=8, prefix_cache_size=None):
    torch.manual_seed(0)
    model = HelixLM(**_ARGS)
    model.eval()
    return build_replicas(model, ByteVocab(), device="cpu",
                          vocab_size=_VOCAB, replicas=replicas,
                          route_tokens=route_tokens,
                          prefix_cache_size=prefix_cache_size)


def _greedy(max_tokens=4):
    return SamplingConfig(temperature=0.0, rep_penalty=1.0, min_p=0.0,
                          ban_leading_punct=False, max_tokens=max_tokens)


def _tokens(result):
    return [s["tok"] for s in result.steps]


def test_route_affinity_and_spread():
    """同一前缀恒等同一副本；不同前缀应分布到多个副本。"""
    pool = _pool(replicas=3, route_tokens=4)
    prompt = [7, 8, 9, 10]
    idx = pool.pick(prompt)
    assert pool.pick(prompt + [11, 12]) == idx          # route_tokens 之后不影响
    assert pool.pick(prompt) == idx                    # 稳定

    seen = {pool.pick([1, i, 3, 4, 5]) for i in range(40)}
    assert len(seen) > 1                               # 不是全压在一个副本

    assert pool.pick_text("hello") == pool.pick_text("hello")


def test_replicas_share_weights_and_outputs():
    """同设备副本共享权重，因此同一 prompt 在任一副本上输出一致。"""
    pool = _pool(replicas=2)
    assert len(pool) == 2
    assert pool.engines[0].model is pool.engines[1].model

    cfg = _greedy()
    ref = _tokens(pool.engines[0].generate("hello world", cfg,
                                           return_steps=True))
    for eng in pool.engines[1:]:
        assert _tokens(eng.generate("hello world", cfg,
                                    return_steps=True)) == ref
    assert _tokens(pool.generate("hello world", cfg, return_steps=True)) == ref


def test_pool_generate_batch_keeps_order_and_groups():
    """generate_batch 先按副本分组、再按原顺序拼回。"""
    pool = _pool(replicas=2, route_tokens=4)
    prompts = ["ab", "hello", "ab", "xyz", "", "hello world"]
    cfg = _greedy(max_tokens=5)
    out = pool.generate_batch(prompts, [cfg] * len(prompts),
                              max_batch=3, return_steps=True)

    assert len(out) == len(prompts)
    for p, got in zip(prompts, out):
        assert _tokens(got) == _tokens(pool.generate(p, cfg,
                                                     return_steps=True))
    st = pool.last_batch_stats
    assert st["replicas"] == 2 and 1 <= st["groups"] <= len(prompts)
    assert st["max_batch_seen"] >= 1


def test_pool_prefix_cache_aggregates():
    """同 prompt 二次请求命中，聚合统计可被 /healthz 直接读取。"""
    pool = _pool(replicas=2)
    cfg = _greedy()
    long_prompt = "the quick brown fox jumps over the lazy dog"

    pool.generate(long_prompt, cfg)
    assert pool.prefix_cache.stats()["hits"] == 0
    pool.generate(long_prompt, cfg)

    agg = pool.prefix_cache.stats()
    assert agg["hits"] == 1
    assert agg["saved_tokens"] > 0
    assert agg["entries"] >= 1
    assert pool.stats()["replicas"] == 2


def test_pool_requires_single_cache_kind():
    """副本 cache 结构不一致时显式报错，不做隐式降级。"""
    import types

    def stub(kind):
        return types.SimpleNamespace(
            model=types.SimpleNamespace(batched_decode_kind=kind))

    try:
        ReplicaPool([stub("ssm"), stub("transformer")])
    except ValueError as exc:
        assert "cache 类型不一致" in str(exc)
    else:
        raise AssertionError("混用不同 cache 类型应报错")
