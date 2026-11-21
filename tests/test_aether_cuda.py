"""AetherFlow CUDA 后端对拍。

设计目标
--------
- 没装 cupy / 没可用设备时**显式 skip 并给出原因**，而不是伪装通过；
- 有设备时，用小 Llama / Helix 模型把 ``CudaBackend`` 与 ``ReferenceBackend``
  逐 token 比较，确认图在真机上的数值与 CPU 语义一致；
- 图里用到的算子若超出后端能力面，同样 skip（这是能力边界，不是数值错误）。

给用户在自己机器上执行的独立入口是 ``scripts/verify_aetherflow_cuda.py``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cloumi_infer.aether import available
from cloumi_infer.aether.model import AetherCausalLM
from cloumi_infer.helix import HelixLM
from cloumi_infer.llama import LlamaConfig, LlamaLM

pytestmark = pytest.mark.skipif(
    not available(), reason="未找到可用的 aetherflow（需与 CloumiInfer 同级或设置 CLOUMI_AETHERFLOW_PATH）"
)

# GPU 与 numpy 参考实现不是同一套指令：f32 上 5e-3 的绝对误差对 4 步以内的
# 递推足够严格（权重随机初始化时 logits 量级约在个位数）。
_ATOL = 5e-3
_RTOL = 5e-3


@pytest.fixture(scope="module")
def af():
    from cloumi_infer.aether import import_af

    return import_af()


@pytest.fixture(scope="module")
def cuda_backend(af):
    if not torch.cuda.is_available():
        pytest.skip("torch 看不到 CUDA 设备")
    try:
        backend = af.get_backend("cuda", fallback=False)
    except Exception as exc:  # 驱动 / cupy / 设备初始化失败
        pytest.skip("CUDA 后端不可用：%s" % exc)
    return backend


def _llama():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        intermediate_size=32,
        max_position=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = LlamaLM(cfg)
    model.eval()
    return model


def _helix():
    torch.manual_seed(0)
    model = HelixLM(
        vocab_size=32,
        embed=16,
        num_layers=2,
        max_seq=64,
        dropout=0.0,
        d_state=8,
        n_scales=2,
        window=4,
        n_heads=4,
        expand=1,
        qkv_rank=0,
        kv_heads=2,
        use_rope=True,
    )
    model.eval()
    return model


def _rollout(wrapper, backend, tokens):
    """逐 token 走一遍 step，返回 logits 序列与最终 cache。"""
    wrapper._backend = backend
    caches = wrapper.create_cache(batch=1)
    logits = []
    for tok in tokens:
        out = wrapper.step(torch.tensor([tok], dtype=torch.long), caches)
        logits.append(out.detach().numpy())
    return np.stack(logits), caches


def _compare(wrapper, af, cuda_backend, tokens):
    ref_backend = af.ReferenceBackend()
    ref_logits, ref_caches = _rollout(wrapper, ref_backend, tokens)
    try:
        got_logits, got_caches = _rollout(wrapper, cuda_backend, tokens)
    except af.BackendCapabilityError as exc:
        pytest.skip("CUDA 后端能力面不覆盖该图：%s" % exc)

    np.testing.assert_allclose(got_logits, ref_logits, atol=_ATOL, rtol=_RTOL)

    # cache 也要对齐：logits 正确但状态漂移会在后续步才暴露。
    for i, (want, got) in enumerate(zip(ref_caches, got_caches)):
        for key in want:
            if key == "pos":
                assert int(got[key]) == int(want[key])
                continue
            np.testing.assert_allclose(
                np.asarray(got[key]), np.asarray(want[key]),
                atol=_ATOL, rtol=_RTOL, err_msg="layer %d cache %r" % (i, key),
            )


def test_cuda_backend_name(af, cuda_backend):
    assert cuda_backend.name == "cuda"


def test_cuda_matches_reference_llama(af, cuda_backend):
    wrapper = AetherCausalLM(_llama())
    _compare(wrapper, af, cuda_backend, [3, 7, 11, 5])


def test_cuda_matches_reference_helix(af, cuda_backend):
    wrapper = AetherCausalLM(_helix())
    _compare(wrapper, af, cuda_backend, [3, 7, 11, 5])
