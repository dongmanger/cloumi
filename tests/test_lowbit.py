"""低比特量化验收：误差界、形状、量化/反量化、Llama 端到端、fp16。"""

import pytest
import torch
from torch.testing import assert_close

from cloumi_infer.llama import LlamaConfig, LlamaLM
from cloumi_infer.lowbit import (Int4WeightLinear, Int8WeightLinear,
                                 dequantize_model, from_float,
                                 quantize_model)

_BASE = dict(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
             num_kv_heads=2, head_dim=8, intermediate_size=64,
             max_position=64)


def _tiny(**kw):
    torch.manual_seed(0)
    args = dict(_BASE)
    args.update(kw)
    m = LlamaLM(LlamaConfig(**args))
    m.eval()
    return m


def test_int8_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    lin = torch.nn.Linear(128, 64)
    lin.weight.data = w.clone()
    q = from_float(lin, bits=8)
    assert isinstance(q, Int8WeightLinear)
    err = (q.dequantized_weight() - w).abs().max().item()
    assert err / w.abs().max().item() < 1e-2


def test_int4_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    lin = torch.nn.Linear(128, 64)
    lin.weight.data = w.clone()
    q = from_float(lin, bits=4)
    assert isinstance(q, Int4WeightLinear)
    assert q.weight.dtype == torch.uint8
    err = (q.dequantized_weight() - w).abs().max().item()
    assert err / w.abs().max().item() < 1.6e-1


@pytest.mark.parametrize("bits", [8, 4])
def test_linear_shapes_odd_in_features(bits):
    torch.manual_seed(0)
    lin = torch.nn.Linear(7, 5, bias=True)      # 奇数 in：int4 需要补齐
    m = from_float(lin, bits=bits)
    x = torch.randn(2, 3, 7)
    out = m(x)
    assert out.shape == (2, 3, 5)
    assert m.dequantized_weight().shape == (5, 7)

    no_bias = from_float(torch.nn.Linear(7, 5, bias=False), bits=bits)
    assert no_bias.bias is None
    assert no_bias(x).shape == (2, 3, 5)


def test_quantize_model_skips_vocab_and_norm():
    m = _tiny()
    stats = quantize_model(m, bits=8)
    assert isinstance(m.tok_emb, torch.nn.Embedding)
    assert isinstance(m.out_head, torch.nn.Linear)      # 默认不量化
    assert isinstance(m.layers[0].attn.q_proj, Int8WeightLinear)
    assert isinstance(m.layers[0].attn.o_proj, Int8WeightLinear)
    assert isinstance(m.layers[0].mlp.down, Int8WeightLinear)
    # 每层 attn 4 + mlp 3 = 7，共 2 层
    assert stats["replaced"] == 14
    assert "out_head" in stats["skipped"]
    assert stats["weight_bytes"] < stats["float_bytes"]


def test_llama_int8_logits_close():
    m = _tiny()
    ids = torch.tensor([[1, 5, 6, 7, 8]])
    with torch.no_grad():
        ref = m(ids)[0]
    quantize_model(m, bits=8)
    with torch.no_grad():
        got = m(ids)[0]
    assert (got - ref).abs().max().item() < 5e-2


def test_dequantize_restores_float_linear():
    m = _tiny()
    before = m.layers[0].attn.q_proj.weight.detach().clone()
    quantize_model(m, bits=4)
    dequantize_model(m)
    lin = m.layers[0].attn.q_proj
    assert isinstance(lin, torch.nn.Linear)
    assert lin.weight.dtype == torch.float32
    err = (lin.weight.detach() - before).abs().max().item()
    assert err / before.abs().max().item() < 1.6e-1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 路径需要 CUDA")
def test_fp16_matches_fp32():
    m = _tiny(vocab_size=256).cuda()
    ids = torch.tensor([[1, 5, 6, 7, 8]], device="cuda")
    with torch.no_grad():
        ref = m(ids)[0].float()
    m.to_half()
    with torch.no_grad():
        got = m(ids)[0].float()
    assert_close(got, ref, atol=2e-2, rtol=1e-2)


def test_aether_int8_matches_torch():
    """AetherFlow 图走 linear_i8，与 torch 反量化路径逐位对齐。"""
    from cloumi_infer.aether import available
    if not available():
        pytest.skip("未找到 aetherflow（可选依赖）")
    from cloumi_infer.aether.model import AetherCausalLM

    m = _tiny(vocab_size=32)
    quantize_model(m, bits=8)
    ids = torch.tensor([[1, 5, 6, 7]])
    with torch.no_grad():
        want = m.prefill(ids, m.create_cache(batch=1))

    aeth = AetherCausalLM(m, bucket=8)
    assert aeth.quant == "int8"
    got = aeth.prefill(ids, aeth.create_cache(batch=1))
    assert_close(got, want, atol=1e-5, rtol=1e-4)
