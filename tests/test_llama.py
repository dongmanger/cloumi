"""Llama 通用路径验收：配置解析、prefill/step 一致性、分块 prefill、引擎对接。"""

import pytest
import torch
from torch.testing import assert_close

from cloumi_infer.engine import InferenceEngine
from cloumi_infer.llama import LlamaConfig, LlamaLM, RotaryEmbedding
from cloumi_infer.sampling import SOS, SamplingConfig, Sampler
from cloumi_infer.tokenizer import ByteVocab

_BASE = dict(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
             num_kv_heads=2, head_dim=8, intermediate_size=64,
             max_position=64)


def _model(**kw):
    torch.manual_seed(0)
    args = dict(_BASE)
    args.update(kw)
    cfg = LlamaConfig(**args)
    m = LlamaLM(cfg)
    m.eval()
    return m


def test_config_from_hf_dict():
    raw = {
        "vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 3,
        "num_attention_heads": 8, "num_key_value_heads": 2,
        "intermediate_size": 176, "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6, "rope_theta": 500000.0,
        "tie_word_embeddings": True, "hidden_act": "silu",
        "architectures": ["LlamaForCausalLM"], "some_unknown": 1,
    }
    cfg = LlamaConfig.from_dict(raw)
    assert cfg.num_layers == 3 and cfg.num_heads == 8 and cfg.num_kv_heads == 2
    assert cfg.max_position == 512 and cfg.head_dim == 8
    assert cfg.architectures == ("LlamaForCausalLM",)
    assert cfg.signature() == LlamaConfig.from_dict(raw).signature()


def test_prefill_matches_incremental_step():
    m = _model()
    ids = torch.tensor([[SOS, 5, 6, 7, 8]])
    with torch.no_grad():
        caches = m.create_cache(batch=1, device="cpu")
        pre = m.prefill(ids, caches)                 # [1, V]
        inc_caches = m.create_cache(batch=1, device="cpu")
        inc = torch.stack([m.step(torch.tensor([t]), inc_caches)[0]
                           for t in ids[0].tolist()])
    assert_close(pre[0], inc[-1], atol=1e-5, rtol=1e-4)
    assert_close(inc, m(ids)[0], atol=1e-5, rtol=1e-4)


def test_chunked_prefill_uses_explicit_causal_mask():
    m = _model()
    ids = torch.tensor([[SOS, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        full = m(ids)[0]                             # [T, V]
        caches = m.create_cache(batch=1, device="cpu")
        a = m.prefill(ids[:, :4], caches)            # 位置 3
        b = m.prefill(ids[:, 4:], caches)            # 位置 5
    assert caches[0]["len"] == 6
    assert_close(a[0], full[3], atol=1e-5, rtol=1e-4)
    assert_close(b[0], full[5], atol=1e-5, rtol=1e-4)


def test_gqa_cache_shape_and_mha_path():
    m = _model()
    caches = m.create_cache(batch=2, device="cpu")
    # GQA：kv cache 只存 num_kv_heads 个头
    assert caches[0]["k"].shape == (2, 2, 0, 8)
    with torch.no_grad():
        m.prefill(torch.tensor([[SOS, 5, 6]]).repeat(2, 1), caches)
    assert caches[0]["k"].shape == (2, 2, 3, 8)
    assert caches[-1]["len"] == 3

    # MHA（num_kv_heads == num_heads）同样可用
    mha = _model(num_kv_heads=4)
    with torch.no_grad():
        out = mha(torch.tensor([[SOS, 5, 6, 7]]))
    assert out.shape == (1, 4, 64)


def test_rope_scaling_variants():
    base = RotaryEmbedding(LlamaConfig(**_BASE))
    lin = RotaryEmbedding(LlamaConfig(rope_scaling={"rope_type": "linear",
                                                    "factor": 2.0}, **_BASE))
    assert_close(lin.inv_freq, base.inv_freq / 2.0)
    l3 = RotaryEmbedding(LlamaConfig(
        rope_scaling={"rope_type": "llama3", "factor": 8.0,
                      "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 8192}, **_BASE))
    assert l3.inv_freq.shape == base.inv_freq.shape
    assert not torch.allclose(l3.inv_freq, base.inv_freq)
    with pytest.raises(NotImplementedError):
        RotaryEmbedding(LlamaConfig(rope_scaling={"rope_type": "yarn",
                                                  "factor": 2.0}, **_BASE))


def test_tie_embeddings_and_bias_switch():
    tied = _model(tie_word_embeddings=True)
    assert tied.out_head.weight is tied.tok_emb.weight
    biased = _model(attention_bias=True, mlp_bias=True)
    assert biased.layers[0].attn.q_proj.bias is not None
    assert biased.layers[0].mlp.down.bias is not None


def test_engine_drives_llama_lm():
    m = _model(vocab_size=256)
    eng = InferenceEngine(m, ByteVocab(), device="cpu", vocab_size=256)
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0, max_tokens=8)
    r = eng.generate("hello", cfg)
    assert r.completion_tokens >= 1
    # 批处理采样接口与单序列结果一致（贪心）
    logits = torch.randn(3, 256)
    sampler = Sampler(cfg, None, vocab_size=256)
    batched = sampler.logits_to_tokens(logits, [[], [4], [5, 6]])
    single = torch.tensor([sampler.logits_to_token(logits[i], g)
                           for i, g in enumerate([[], [4], [5, 6]])])
    assert torch.equal(batched, single)


def test_incremental_decoder_matches_full_decode():
    """增量解码必须与全量 decode 逐字符一致（含跨 token 的多字节字符）。"""
    from cloumi_infer.tokenizer import (ChineseVocab, HFBPEVocab,
                                        IncrementalDecoder, _B2U)

    samples = ["你好，世界", "abc中文", ""]
    for vocab in (ByteVocab(), ChineseVocab()):
        for text in samples:
            ids = vocab.encode(text)
            dec = IncrementalDecoder(vocab)
            assert "".join(dec.feed(t) for t in ids) == vocab.decode(ids)

    # byte-level BPE：一个中文字符被拆成 3 个 token，尾部字节需暂存等补齐
    pieces = [_B2U[b] for b in "你".encode("utf-8")]
    hf = HFBPEVocab({c: i + 4 for i, c in enumerate(pieces)}, [])
    dec = IncrementalDecoder(hf)
    out = [dec.feed(hf.tok2id[c]) for c in pieces]
    assert out[:2] == ["", ""] and "".join(out) == "你"


def test_stream_text_matches_non_stream():
    """流式 delta 拼接后的文本与非流式结果一致。"""
    m = _model(vocab_size=256)
    eng = InferenceEngine(m, ByteVocab(), device="cpu", vocab_size=256)
    cfg = SamplingConfig(temperature=0.0, rep_penalty=1.0, max_tokens=16)
    streamed = "".join(x for x in eng.generate("hello", cfg, stream=True)
                       if isinstance(x, str))
    assert streamed == eng.generate("hello", cfg).text
