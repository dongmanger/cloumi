"""HLM（Helix）推理优化的回归用例。

这些优化都不改变数学：原地累加 / 短路零加法只省内存分配与广播；torch.compile
是可选开关（默认关闭）且失败回退 eager。因此这里验证「优化后 step 仍与全量
forward 一致」，而不是比较性能数字。
"""

import warnings

import torch
from torch.testing import assert_close

from cloumi_infer.compile_support import maybe_compile
from cloumi_infer.helix import HelixLM
from cloumi_infer.sampling import SOS


def _model(**kw):
    torch.manual_seed(0)
    args = dict(vocab_size=64, embed=32, num_layers=2, max_seq=16,
                d_state=8, window=8, n_heads=2, dropout=0.0)
    args.update(kw)
    m = HelixLM(**args)
    m.eval()
    return m


def _check_step_matches_forward(m, atol=1e-6, rtol=1e-5):
    seq = [SOS, 5, 6, 7, 8]
    with torch.no_grad():
        full = m(torch.tensor([seq]))[0]          # [T, V]
        caches = m.create_cache(batch=1, device="cpu")
        inc = torch.stack([m.step(torch.tensor([t]), caches)[0] for t in seq])
    assert_close(inc, full, atol=atol, rtol=rtol)


def test_helix_step_unchanged():
    """默认双通路：step 的原地累加 / 原地加残差不改变数值。"""
    _check_step_matches_forward(_model())


def test_helix_step_with_memory_path():
    """显式记忆通路开启时（acc 多一次累加）step 仍与全量 forward 一致。"""
    _check_step_matches_forward(_model(use_memory=True), atol=1e-5, rtol=1e-4)


def test_compile_fallback(monkeypatch):
    """torch.compile 抛错时回退 eager 原函数，并给出 warning。"""
    monkeypatch.setenv("CLOUMI_COMPILE", "1")
    import torch._dynamo

    old = torch._dynamo.config.suppress_errors
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", old)

    def boom(*args, **kwargs):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(torch, "compile", boom, raising=False)

    def fn(x):
        return x

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = maybe_compile(fn)
    assert got is fn
    assert any("torch.compile" in str(w.message) for w in caught)


def test_compile_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CLOUMI_COMPILE", raising=False)

    def fn(x):
        return x

    assert maybe_compile(fn) is fn


def test_bench_smoke():
    """bench 走 Session.step（含 step_fn 注入点），返回速度与内存口径字段。"""
    from cloumi_infer.engine import InferenceEngine

    eng = InferenceEngine(_model(), None, "cpu", vocab_size=64)
    out = eng.bench("你好", max_tokens=4, repeats=2)
    assert out["runs"]
    assert "avg_tokens_per_s" in out
    assert out["peak_mem_scope"] in ("cuda", "cpu-tracemalloc")


def _step_logits(m, seq):
    """纯逐 token 路径：返回 [T,V] logits 与最终 caches（作为对拍基准）。"""
    caches = m.create_cache(batch=1, device="cpu")
    logits = torch.stack([m.step(torch.tensor([t]), caches)[0] for t in seq])
    return logits, caches


def test_helix_prefill_matches_step_path():
    """并行 prefill 的末位 logits 与导出的 SSM/窗口 KV 与逐 token 路径一致。"""
    m = _model()
    seq = [SOS, 5, 6, 7, 8, 9]
    with torch.no_grad():
        caches = m.create_cache(batch=1, device="cpu")
        pre = m.prefill(torch.tensor([seq]), caches)          # [1, V]
        ref, ref_caches = _step_logits(m, seq)
    assert pre.shape == (1, 64)
    assert_close(pre[0], ref[-1], atol=1e-4, rtol=1e-4)
    assert caches[0]["pos"] == len(seq)
    for a, b in zip(caches, ref_caches):
        assert_close(a["ssm"], b["ssm"], atol=1e-4, rtol=1e-4)
        assert_close(a["k"], b["k"], atol=1e-4, rtol=1e-4)
        assert_close(a["v"], b["v"], atol=1e-4, rtol=1e-4)


def test_helix_prefill_then_step_matches_pure_step():
    """prefill 之后的增量解码与纯逐 token 解码逐位一致（状态导出正确）。"""
    m = _model()
    head, tail = [SOS, 5, 6, 7, 8], [9, 10, 11, 12, 13]
    with torch.no_grad():
        caches = m.create_cache(batch=1, device="cpu")
        m.prefill(torch.tensor([head]), caches)
        got = torch.stack([m.step(torch.tensor([t]), caches)[0] for t in tail])
        ref, _ = _step_logits(m, head + tail)
    assert_close(got, ref[len(head):], atol=1e-4, rtol=1e-4)


def test_helix_chunked_prefill_matches_single_shot():
    """分块 prefill（总长 > window）与一次 prefill 一致：跨块 SSM 状态 + 历史 KV 都要续上。"""
    m = _model()
    seq = [SOS, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    with torch.no_grad():
        a = m.create_cache(batch=1, device="cpu")
        m.prefill(torch.tensor([seq[:3]]), a)
        m.prefill(torch.tensor([seq[3:7]]), a)
        last_a = m.prefill(torch.tensor([seq[7:]]), a)
        b = m.create_cache(batch=1, device="cpu")
        last_b = m.prefill(torch.tensor([seq]), b)
        full = m(torch.tensor([seq]))[0]
    assert_close(last_a[0], last_b[0], atol=1e-4, rtol=1e-4)
    assert_close(last_a[0], full[-1], atol=1e-4, rtol=1e-4)
    assert a[0]["pos"] == b[0]["pos"] == len(seq)
    for ca, cb in zip(a, b):
        assert_close(ca["ssm"], cb["ssm"], atol=1e-4, rtol=1e-4)
        assert_close(ca["k"], cb["k"], atol=1e-4, rtol=1e-4)


def test_helix_prefill_falls_back_with_stateful_modules():
    """有状态附属模块（memory）时自动回退逐 token，结果与基准路径逐位一致。"""
    m = _model(use_memory=True)
    assert not m._can_parallel_prefill()
    seq = [SOS, 5, 6, 7, 8]
    with torch.no_grad():
        caches = m.create_cache(batch=1, device="cpu")
        pre = m.prefill(torch.tensor([seq]), caches)
        ref, _ = _step_logits(m, seq)
    assert_close(pre[0], ref[-1], atol=1e-6, rtol=1e-5)
