"""AetherFlow 图后端与 torch 骨干的数值对拍。

这些用例要求 CloumiInfer 同级目录存在 aetherflow 仓库（或设置了
``CLOUMI_AETHERFLOW_PATH``）；没有就整体跳过，不让 CI 因可选依赖变红。
"""

import pytest
import torch

from cloumi_infer.aether import available

pytestmark = pytest.mark.skipif(
    not available(), reason="未找到可用的 aetherflow（可选依赖，跳过图后端用例）"
)


def _llama():
    from cloumi_infer.llama import LlamaConfig, LlamaLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, num_layers=2, num_heads=4,
                      num_kv_heads=2, head_dim=4, intermediate_size=32,
                      max_position=64, tie_word_embeddings=True)
    return LlamaLM(cfg).eval()


def _helix(**kw):
    from cloumi_infer.helix import HelixLM

    torch.manual_seed(0)
    args = dict(vocab_size=32, embed=16, num_layers=2, max_seq=64, dropout=0.0,
                d_state=8, n_scales=2, window=4, n_heads=4, expand=1,
                qkv_rank=0, kv_heads=2, use_rope=True)
    args.update(kw)
    return HelixLM(**args).eval()


def test_backend_env_selection(monkeypatch):
    """CLOUMI_AETHER_BACKEND：默认 reference，auto 无硬件时回退，显式 cuda 报错。"""
    from cloumi_infer.aether.model import AetherCausalLM

    w = AetherCausalLM(_helix())
    monkeypatch.setenv("CLOUMI_AETHER_BACKEND", "reference")
    assert "reference" in type(w.backend).__name__.lower()

    monkeypatch.setenv("CLOUMI_AETHER_BACKEND", "auto")
    assert AetherCausalLM(_helix()).backend is not None

    if not torch.cuda.is_available():
        monkeypatch.setenv("CLOUMI_AETHER_BACKEND", "cuda")
        with pytest.raises(Exception):
            AetherCausalLM(_helix()).backend


def test_llama_prefill_and_step_match_torch():
    from cloumi_infer.aether.model import AetherCausalLM

    m = _llama()
    aeth = AetherCausalLM(m, bucket=8)
    ids = torch.tensor([[1, 5, 9, 3], [2, 7, 4, 6]])

    ref_pre = m.create_cache(batch=2)
    aeth_pre = aeth.create_cache(batch=2)
    with torch.no_grad():
        want = m.prefill(ids, ref_pre)
        got = aeth.prefill(ids, aeth_pre)
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)

        next_ids = torch.tensor([[4], [11]])
        torch.testing.assert_close(aeth.step(next_ids, aeth_pre),
                                   m.step(next_ids, ref_pre),
                                   atol=1e-6, rtol=1e-5)

    with torch.no_grad():
        full = aeth.forward(ids)
    assert tuple(full.shape) == (2, 4, 32)
    torch.testing.assert_close(full[:, -1], want, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("extra", [
    {},
    {"qkv_rank": 4},
    {"use_mla": True, "kv_rank": 4},
    {"use_rope": False},
    {"window": 1},
    {"kv_heads": 4},
    {"use_hadamard": True},
    {"use_route_gate": True},
    {"use_rwkv_cm": True},
    {"use_hadamard": True, "use_route_gate": True},
])
def test_helix_step_matches_torch(extra):
    from cloumi_infer.aether.model import AetherCausalLM

    m = _helix(**extra)
    aeth = AetherCausalLM(m)
    ids = torch.randint(0, 32, (2, 6))

    ref = m.create_cache(batch=2)
    cache = aeth.create_cache(batch=2)
    with torch.no_grad():
        for t in range(ids.shape[1]):
            tok = ids[:, t]
            torch.testing.assert_close(aeth.step(tok, cache), m.step(tok, ref),
                                       atol=1e-6, rtol=1e-5)


def test_helix_forward_and_prefill_match_torch():
    from cloumi_infer.aether.model import AetherCausalLM

    m = _helix()
    aeth = AetherCausalLM(m)
    ids = torch.tensor([[3, 8, 1, 12], [9, 2, 7, 5]])

    ref = m.create_cache(batch=2)
    with torch.no_grad():
        want = torch.stack([m.step(ids[:, t], ref) for t in range(ids.shape[1])],
                           dim=1)
        full = aeth.forward(ids)
    torch.testing.assert_close(full, want, atol=1e-6, rtol=1e-5)

    cache = aeth.create_cache(batch=2)
    last = aeth.prefill(ids, cache)
    torch.testing.assert_close(last, want[:, -1], atol=1e-6, rtol=1e-5)
    assert all(entry["pos"] == ids.shape[1] for entry in cache)


def test_helix_rejects_unsupported_features():
    from cloumi_infer.aether.model import AetherCausalLM

    m = _helix(use_engram=True)
    with pytest.raises(NotImplementedError) as err:
        AetherCausalLM(m)
    assert "engram" in str(err.value)


def test_helix_drives_engine():
    from cloumi_infer.aether.model import AetherCausalLM
    from cloumi_infer.engine import InferenceEngine
    from cloumi_infer.sampling import SamplingConfig

    eng = InferenceEngine(AetherCausalLM(_helix()), None, "cpu")
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0,
                         ban_leading_punct=False, max_tokens=3)
    r = eng.generate("ab", cfg)
    assert isinstance(r.text, str)


def test_missing_weights_are_reported():
    from cloumi_infer.aether.model import AetherCausalLM

    aeth = AetherCausalLM(_helix())
    aeth.weights.pop("w.layers.0.out_proj.weight")
    with pytest.raises(RuntimeError) as err:
        aeth._helix_graph(1)
    assert "out_proj" in str(err.value)
