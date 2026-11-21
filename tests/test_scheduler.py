"""M4 验收：分页 KV、连续批处理一致性、动态增删、抢占。"""

import pytest
import torch

from cloumi_infer.engine import InferenceEngine
from cloumi_infer.helix import HelixLM
from cloumi_infer.kv_cache import PagedCacheFullError, PagedCacheList, PagedKVCache
from cloumi_infer.llama import LlamaConfig, LlamaLM
from cloumi_infer.sampling import SamplingConfig
from cloumi_infer.scheduler import ContinuousBatcher
from cloumi_infer.tokenizer import ByteVocab

_VOCAB = 260  # ByteVocab：256 字节 + 4 特殊 token

_CFG = dict(vocab_size=_VOCAB, hidden_size=32, num_layers=2, num_heads=4,
            num_kv_heads=2, head_dim=8, intermediate_size=64,
            max_position=96)


def _engine():
    torch.manual_seed(0)
    model = LlamaLM(LlamaConfig(**_CFG))
    model.eval()
    return InferenceEngine(model, ByteVocab(), device="cpu", vocab_size=_VOCAB)


def _greedy(max_tokens=6, min_gen=0):
    return SamplingConfig(temperature=0.0, rep_penalty=1.0, min_p=0.0,
                          ban_leading_punct=False, max_tokens=max_tokens,
                          min_gen=min_gen)


def _tokens(result):
    return [s["tok"] for s in result.steps]


# ------------------------------------------------------------------ 批处理

def test_batch_matches_single_sequence():
    """批内每步 position / padding mask 正确时，应与逐条生成逐 token 一致。"""
    eng = _engine()
    cfg = _greedy(max_tokens=6, min_gen=6)
    prompts = ["ab", "", "hello"]

    singles = [_tokens(eng.generate(p, cfg, return_steps=True))
               for p in prompts]

    outs = eng.generate_batch(prompts, [cfg] * len(prompts), max_batch=3,
                              return_steps=True)
    for expect, got in zip(singles, outs):
        assert _tokens(got) == expect
    assert eng.last_batch_stats["max_batch_seen"] == 3
    assert eng.last_batch_stats["serial"] is False

    with pytest.raises(ValueError):
        eng.generate_batch(["a"], [SamplingConfig(decode_mode="silent-dash")])


def test_dynamic_add_and_cancel_no_leak():
    """入队/取消/再次入队后状态必须收干净，不允许残留活跃序列。"""
    eng = _engine()
    cfg = _greedy(max_tokens=5, min_gen=4)
    batcher = ContinuousBatcher(eng.model, eng.vocab, _VOCAB, max_batch=3)

    r1 = batcher.add([5, 6], cfg)
    r2 = batcher.add([7], cfg)
    assert batcher.cancel(r2)
    out = batcher.run()

    assert out[r1].completion_tokens == 5
    assert out[r1].finish_reason == "length"
    assert out[r2].finish_reason == "cancelled"
    assert out[r2].completion_tokens == 0

    r3 = batcher.add([8, 9, 10], cfg)
    out = batcher.run()
    assert out[r3].completion_tokens == 5

    assert batcher.stats["added"] == 3
    assert batcher.stats["finished"] == 3
    assert batcher.stats["cancelled"] == 1
    assert batcher._active == {}


def test_preempt_when_max_seq_exceeded():
    """超 max_seq 必须显式抢占并标记，不允许静默截断成空回答。"""
    eng = _engine()
    cfg = _greedy(max_tokens=8, min_gen=8)
    out = eng.generate_batch(["abc"], [cfg], max_batch=1, max_seq=5)[0]

    assert out.finish_reason == "preempted"
    assert 0 < out.completion_tokens < 8
    assert eng.last_batch_stats["preempted"] == 1


# ------------------------------------------------------------------ 分页 KV

def test_paged_append_gather_across_blocks():
    cache = PagedKVCache(2, 2, 4, num_blocks=4, block_size=3,
                         dtype=torch.float32)
    assert cache.allocate("s", 0) == []

    k = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)
    v = k + 100.0
    for t in range(5):                       # 5 token 跨 2 块
        cache.append("s", 0, k[t], v[t])

    assert cache.length("s") == 5
    assert len(cache.block_table("s")) == 2  # ceil(5 / 3)
    gk, gv = cache.gather("s", 0)
    assert torch.allclose(gk, k) and torch.allclose(gv, v)
    assert cache.stats()["used_tokens"] == 5

    # int8 量化路径：误差有界，跨块读取形状正确
    q = PagedKVCache(1, 1, 2, num_blocks=2, block_size=2, dtype=torch.int8)
    q.allocate("t", 0)
    q.set_scales(torch.full((1, 1), 0.05), torch.full((1, 1), 0.05))
    for _ in range(3):
        q.append("t", 0, torch.ones(1, 1, 2), torch.ones(1, 1, 2))
    qk, _ = q.gather("t", 0)
    assert qk.shape == (3, 1, 2) and torch.allclose(qk, torch.ones(3, 1, 2))

    cache.free("s")
    assert cache.stats()["free_blocks"] == 4
    assert cache.block_table("s") == []


def test_paged_cache_full_raises():
    cache = PagedKVCache(1, 1, 2, num_blocks=1, block_size=2)
    cache.allocate("a")
    cache.append("a", 0, torch.zeros(2, 1, 2), torch.zeros(2, 1, 2))

    with pytest.raises(PagedCacheFullError):
        cache.append("a", 0, torch.zeros(1, 1, 2), torch.zeros(1, 1, 2))
    with pytest.raises(PagedCacheFullError):
        cache.allocate("b", 1)

    # 释放后块可被复用
    cache.free("a")
    cache.allocate("b", 1)
    assert cache.stats()["used_blocks"] == 1


def test_paged_cache_list_matches_continuous_kv():
    """PagedCacheList 接入模型后，逐步 logits / KV 与连续 cache 逐位一致。"""
    torch.manual_seed(0)
    model = LlamaLM(LlamaConfig(**_CFG))
    model.eval()
    ids = [4, 5, 6, 7, 8, 9]
    pool = PagedKVCache(model.num_layers, model.num_kv_heads, model.head_dim,
                        num_blocks=8, block_size=4, dtype=torch.float32)
    view = PagedCacheList(pool, "s", dtype=torch.float32)
    cont = model.create_cache(batch=1, device="cpu")

    with torch.no_grad():
        paged_logits, cont_logits = [], []
        for t in ids:
            paged_logits.append(model.step(torch.tensor([t]), view)[0])
            view.flush()                     # 模型只上报新增 KV，由调用方落池
            cont_logits.append(model.step(torch.tensor([t]), cont)[0])

    for a, b in zip(paged_logits, cont_logits):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    # KV 只存在块池里：gather 结果应与连续 cache 完全相同
    assert pool.length("s") == len(ids)
    assert len(pool.block_table("s")) == 2          # ceil(6 / 4)
    for layer in range(model.num_layers):
        gk, gv = pool.gather("s", layer)
        assert torch.allclose(gk, cont[layer]["k"][0].permute(1, 0, 2),
                              atol=1e-5, rtol=1e-4)
        assert torch.allclose(gv, cont[layer]["v"][0].permute(1, 0, 2),
                              atol=1e-5, rtol=1e-4)
    pool.free("s")
    assert pool.stats()["used_blocks"] == 0


# ------------------------------------------------- SSM（Helix）批内状态拼装

_HELIX = dict(vocab_size=_VOCAB, embed=32, num_layers=2, max_seq=64,
              dropout=0.0, d_state=8, window=8, n_heads=4,
              use_memory=True, n_mem_dyn=8, mem_stride=2)


def _helix():
    torch.manual_seed(0)
    model = HelixLM(**_HELIX)
    model.eval()
    return model


def test_helix_batched_step_matches_per_sequence():
    """不同位置的序列合批后，逐条 logits 必须与单独 step 一致。"""
    from cloumi_infer.scheduler import Sequence

    model = _helix()
    cfg = _greedy()

    def _caches():
        return model.create_cache(batch=1), model.create_cache(batch=1)

    # 单独路径：prompt 长度不同，绝对位置不同
    ca, cb = _caches()
    with torch.no_grad():
        model.prefill(torch.tensor([[1, 2, 3]]), ca)
        model.prefill(torch.tensor([[4, 5, 6, 7, 8]]), cb)
        la = model.step(torch.tensor([9]), ca)
        lb = model.step(torch.tensor([10]), cb)

    # 合批路径：同一 token 同时推进
    ca, cb = _caches()
    with torch.no_grad():
        model.prefill(torch.tensor([[1, 2, 3]]), ca)
        model.prefill(torch.tensor([[4, 5, 6, 7, 8]]), cb)
    batcher = ContinuousBatcher(model, ByteVocab(), _VOCAB, max_batch=2)
    seqs = [Sequence("a", [1, 2, 3], cfg, cache=ca),
            Sequence("b", [4, 5, 6, 7, 8], cfg, cache=cb)]
    with torch.no_grad():
        lg = batcher._batched_step_ssm(seqs, torch.tensor([[9], [10]]))

    assert torch.allclose(lg[0], la[0], atol=1e-5, rtol=1e-4)
    assert torch.allclose(lg[1], lb[0], atol=1e-5, rtol=1e-4)


def test_helix_batch_matches_single_sequence():
    """端到端：不同长度 prompt 合批生成，与逐条贪心输出逐 token 相同。"""
    eng = InferenceEngine(_helix(), ByteVocab(), device="cpu",
                          vocab_size=_VOCAB)
    cfg = _greedy(max_tokens=6, min_gen=6)
    prompts = ["ab", "", "hello world"]

    singles = [_tokens(eng.generate(p, cfg, return_steps=True))
               for p in prompts]
    outs = eng.generate_batch(prompts, [cfg] * len(prompts),
                              max_batch=3, return_steps=True)

    for expect, got in zip(singles, outs):
        assert _tokens(got) == expect
    assert eng.last_batch_stats["serial"] is False
    assert eng.last_batch_stats["max_batch_seen"] == 3


def test_generate_batch_paged_matches_continuous():
    """paged=True 的整条生成路径与连续 KV 逐 token 一致，结束后块全部归还。"""
    eng = _engine()
    cfg = _greedy(max_tokens=5, min_gen=5)
    prompts = ["ab", "hello"]

    expects = [_tokens(eng.generate(p, cfg, return_steps=True))
               for p in prompts]
    outs = eng.generate_batch(prompts, [cfg] * len(prompts), max_batch=2,
                              max_seq=32, return_steps=True, paged=True)
    assert eng.last_batch_stats["paged"] is True
    assert eng.last_batch_stats["max_batch_seen"] == 1   # 分页池按 rid 分配，强制串行
    for expect, got in zip(expects, outs):
        assert _tokens(got) == expect
        assert got.completion_tokens == 5
