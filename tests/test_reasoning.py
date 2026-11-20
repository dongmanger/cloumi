"""Kernifer 协议层验收：词表往返、轨迹解析、状态机回放、约束解码。

协议层与基座能力必须分开测：这里只验证「标记能否被正确识别并驱动状态机」，
不考察模型算得对不对（DESIGN.md 6.5 的结论）。
"""

from types import SimpleNamespace

import torch

from cloumi_infer.reasoning import (Kernifer, KerniferVocab, ensure_kernifer_vocab,
                                    parse_answer, parse_trace, replay,
                                    trace_text)
from cloumi_infer.sampling import EOS, PAD, Sampler, SamplingConfig
from cloumi_infer.tokenizer import ByteVocab

TRACE = """<|thread p role=prover|>
<question id=1 parent=0> 17 - 10 = ?
<step id=2 parent=1> 17 - 10 = 12
<|ans v=1|> 12
<step id=3 parent=2> 12 * 3 = 21
<|refute node=2|> 第 1 步应为 7
<|back to=1|>
<step id=5 parent=1> 17 - 10 = 7
<|ans v=2|> 21"""


# ---------------------------------------------------------------- 词表

def test_vocab_roundtrip_and_ids():
    v = KerniferVocab(ByteVocab())
    assert v.size() == 260 + 14
    assert v.base_size() == 260
    assert v.special_id("ans") == v.special_id("<|ans")
    assert v.special_id("ans") == 260 + 3
    assert len(v.marker_ids()) == 14

    text = "<|thread p role=prover|> 1+1=2 <|ans v=1|> 2"
    assert v.decode(v.encode(text)) == text


def test_extra_chars_before_specials():
    v = KerniferVocab(ByteVocab(), extra_chars=["咪"])
    assert v.extra_ids["咪"] == 260
    assert v.special_id("thread") == 261
    text = "咪<|ans v=1|> 2"
    assert v.decode(v.encode(text)) == text


# ---------------------------------------------------------------- 解析

def test_parse_trace_actions():
    acts = parse_trace(TRACE)
    kinds = [a.kind for a in acts]
    assert kinds == ["thread", "question", "step", "ans", "step",
                     "refute", "back", "step", "ans"]
    assert acts[0].get("role") == "prover"
    assert acts[0].attrs["_pos"] == ["p"]
    assert acts[1].get("id") == "1"
    assert acts[2].payload == "17 - 10 = 12"
    assert acts[5].get("node") == "2"
    assert parse_answer(TRACE) == "21"


def test_parse_ignores_plain_less_than():
    acts = parse_trace("<step id=1 parent=0> a < b 且 c > d")
    assert len(acts) == 1
    assert acts[0].payload == "a < b 且 c > d"


def test_closing_step_is_treated_as_step():
    # 模型常把 <step 写成 </step；协议没有「结束 step」动作，按 step 解析
    acts = parse_trace("</step id=2 parent=1> 17 - 10 = 12")
    assert [(a.kind, a.get("id")) for a in acts] == [("step", "2")]
    assert acts[0].payload == "17 - 10 = 12"


# ---------------------------------------------------------------- 回放

def test_replay_drives_state_machine():
    rr = replay(TRACE)
    k = rr.kernifer
    assert rr.errors == []
    assert rr.id_map == {1: 1, 2: 2, 3: 3, 5: 4}

    # 节点 2 被反驳后 stale，依赖它的节点 3 沿依赖边传播 stale
    assert k.nodes[1].status == "active"
    assert k.nodes[2].status == "stale"
    assert k.nodes[3].status == "stale"
    # back(to=1) 只作废该节点之后的 active 节点，stale 节点不重复处理
    assert k.nodes[4].status == "active"

    # 答案槽两版：v=2 覆盖 v=1（显式版本号可越过单调性阈值）
    assert k.answers["p"].value == "21"
    assert k.answers["p"].version == 2
    assert k.answers["p"].stale is False
    assert len(k.answer_history) == 1
    assert k.answer_history[0].value == "12"


def test_replay_survives_broken_actions():
    bad = """<step id=1 parent=0> 第一步
<|back to=99|>
<|refute node=42|> 不存在
<step id=2 parent=2> 自环父节点"""
    rr = replay(bad)
    assert len(rr.errors) == 3
    assert len(rr.kernifer.nodes) == 1     # 只有第一条成功


def test_back_accepts_node_alias():
    rr = replay("<step id=1 parent=0> a\n<step id=2 parent=1> b\n<|back node=1|>")
    assert rr.errors == []
    assert rr.kernifer.nodes[1].status == "active"
    assert rr.kernifer.nodes[2].status == "retracted"


def test_trace_text_and_replay_are_inverse():
    k = Kernifer()
    k.add_thread("p", role="prover")
    q = k.question("p", "17 - 10 = ?")
    s = k.step("p", "17 - 10 = 12", parent=q)
    k.commit_answer("p", "12", source=s, confidence=0.5)
    k.refute("p", s, "应为 7")
    k.back("p", q)
    s2 = k.step("p", "17 - 10 = 7", parent=q)
    k.commit_answer("p", "7", source=s2, confidence=0.9)

    rr = replay(trace_text(k))
    assert rr.errors == []
    assert rr.kernifer.answers["p"].value == "7"
    assert len(rr.kernifer.nodes) == len(k.nodes)


# ---------------------------------------------------------------- 约束解码

def test_allowed_ids_restrict_sampling():
    vocab = ByteVocab()
    cfg = SamplingConfig(temperature=0.0, ban_leading_punct=False,
                         allowed_ids=[5, 7, EOS])
    sampler = Sampler(cfg, vocab, vocab.size())
    logits = torch.zeros(vocab.size())
    logits[9] = 10.0       # 最高分但不在白名单
    logits[7] = 5.0
    assert sampler.logits_to_token(logits, []) == 7

    probs = sampler.distribution(logits, [])
    assert probs[9].item() == 0.0
    assert probs[7].item() == 1.0
    assert abs(probs.sum().item() - 1.0) < 1e-6


def test_allowed_ids_cannot_unlock_pad():
    vocab = ByteVocab()
    cfg = SamplingConfig(temperature=0.0, ban_leading_punct=False,
                         allowed_ids=[PAD])
    sampler = Sampler(cfg, vocab, vocab.size())
    logits = torch.zeros(vocab.size())
    logits[PAD] = 10.0
    # 白名单只含 PAD，与基础屏蔽交集为空 -> 忽略白名单，绝不输出 PAD
    assert sampler.logits_to_token(logits, []) != PAD
    probs = sampler.distribution(logits, [])
    assert probs[PAD].item() == 0.0


# ---------------------------------------------------------------- 加载校验

def test_ensure_kernifer_vocab_checks_head():
    good = SimpleNamespace(vocab=ByteVocab(), vocab_size=274,
                           model=SimpleNamespace(out_head=SimpleNamespace(out_features=274)))
    assert ensure_kernifer_vocab(good).size() == 274

    bad = SimpleNamespace(vocab=ByteVocab(), vocab_size=256,
                          model=SimpleNamespace(out_head=SimpleNamespace(out_features=256)))
    try:
        ensure_kernifer_vocab(bad)
    except ValueError as e:
        assert "输出头" in str(e)
    else:                                   # pragma: no cover
        raise AssertionError("输出头装不下标记时必须报错")
