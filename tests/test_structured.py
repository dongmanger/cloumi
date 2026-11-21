"""结构化输出约束（regex / EBNF / JSON Schema）与确定性采样验收。

约束层的核心不变量：
1. 自动机只接受完整合法的字节串，非法字符在第一步就被拒绝；
2. EOS 只在自动机处于接受态时作为候选，避免提前截断；
3. 结构化掩码与首 token 标点屏蔽不冲突（JSON 常以 '{' 开头）；
4. 确定性采样的结果只由 (seq_seed, 步数) 决定，与批内其它序列无关。
"""

import warnings

import pytest
import torch

from cloumi_infer.sampling import EOS, Sampler, SamplingConfig
from cloumi_infer.structured import (
    build_constraint,
    compile_grammar,
    compile_json_schema,
    compile_regex,
)
from cloumi_infer.tokenizer import ByteVocab


def _feed(machine, data: bytes):
    st = machine.start()
    for b in data:
        st = machine.step(st, b)
        if st is None:
            return None
    return st


def _cfg(**kw) -> SamplingConfig:
    base = dict(temperature=0.0, top_k=0, min_p=0.0, rep_penalty=1.0,
                ban_leading_punct=True, min_gen=0)
    base.update(kw)
    return SamplingConfig(**base)


def _vocab():
    v = ByteVocab()
    return v, v.size()


# ------------------------------------------------------------ 自动机

def test_regex_rejects_invalid_byte():
    nfa = compile_regex(r"[0-9]{3}")
    assert nfa.accepting(_feed(nfa, b"123"))
    assert _feed(nfa, b"12a") is None
    assert not nfa.accepting(_feed(nfa, b"12"))


def test_regex_alternation_and_quantifier():
    nfa = compile_regex(r"(cat|dog)+!?")
    assert nfa.accepting(_feed(nfa, b"catdog"))
    assert nfa.accepting(_feed(nfa, b"dog!"))
    assert _feed(nfa, b"cow") is None


def test_json_schema_required_and_additional():
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    m = compile_json_schema(schema)
    assert m.accepting(_feed(m, b'{"name":"x"}'))
    assert _feed(m, b"{}") is None
    assert _feed(m, b'{"name":"x","evil":1}') is None
    assert _feed(m, b'{"name":"x","age":1.5}') is None
    assert m.accepting(_feed(m, b'{"name":"x","age":12}'))


def test_json_schema_array_items():
    m = compile_json_schema({"type": "array", "items": {"type": "integer"},
                             "minItems": 1})
    assert m.accepting(_feed(m, b"[1,2,3]"))
    assert _feed(m, b"[]") is None
    assert _feed(m, b"[1,true]") is None


def test_json_schema_unsupported_keyword_is_explicit():
    with pytest.raises(NotImplementedError):
        compile_json_schema({"type": "string", "pattern": "x"})


def test_ebnf_literals_only():
    gr = compile_grammar('s = "Hello" ", " name "!" ; name = "Bob" | "Alice" ;')
    assert gr.accepting(_feed(gr, b"Hello, Bob!"))
    assert gr.accepting(_feed(gr, b"Hello, Alice!"))
    assert _feed(gr, b"Hello, Carl!") is None


# ------------------------------------------------------------ 词表掩码

def test_constraint_first_step_is_exactly_digits():
    vocab, n = _vocab()
    c = build_constraint("[0-9]{3}", vocab, n)
    assert set(c.allowed_tokens()) == {4 + ord(ch) for ch in "0123456789"}


def test_json_object_allows_leading_brace_despite_punct_ban():
    vocab, n = _vocab()
    brace = 4 + ord("{")

    # 模拟「PUNCT_CHARS 恰好命中 '{'」的情形，验证结构化约束会让标点屏蔽让路
    plain = Sampler(_cfg(), vocab, n)
    plain.punct = {brace}
    logits = torch.zeros(n)
    logits[brace] = 100.0
    assert plain.logits_to_token(logits, []) != brace, "无约束时应禁标点开头"

    struct = Sampler(_cfg(structured={"type": "json_object"}), vocab, n)
    struct.punct = {brace}
    logits = torch.zeros(n)
    logits[brace] = 100.0
    assert struct.logits_to_token(logits, []) == brace, "JSON 约束应以 '{' 开头"


def test_structured_eos_only_when_accepting():
    vocab, n = _vocab()
    digits = {4 + ord(ch) for ch in "0123456789"}
    sp = Sampler(_cfg(structured="[0-9]{3}"), vocab, n)
    gen = []
    for _ in range(3):
        logits = torch.zeros(n)
        logits[EOS] = 100.0            # 模型最想停，但约束不允许
        tok = sp.logits_to_token(logits, gen)
        assert tok != EOS
        assert tok in digits
        gen.append(tok)
    logits = torch.zeros(n)
    logits[EOS] = 100.0
    assert sp.logits_to_token(logits, gen) == EOS


def test_structured_conflicts_with_speculative_decode():
    vocab, n = _vocab()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        sp = Sampler(_cfg(structured="[0-9]", decode_mode="silent-dash"), vocab, n)
    assert sp.cfg.decode_mode == "standard"
    assert any("降级" in str(w.message) for w in ws)


# ------------------------------------------------------------ 确定性采样

def test_deterministic_is_batch_invariant():
    vocab, n = _vocab()
    spec = _cfg(temperature=1.0, ban_leading_punct=False,
                seq_seed=1234, deterministic=True)
    torch.manual_seed(7)
    logits = torch.randn(4, n)

    solo = Sampler(spec, vocab, n)
    solo_gen = []
    for _ in range(3):
        solo_gen.append(solo.logits_to_token(logits[0], solo_gen))

    batch = Sampler(spec, vocab, n)
    gens = [[] for _ in range(4)]
    for _ in range(3):
        toks = batch.logits_to_tokens(logits, gens)
        for i in range(4):
            gens[i].append(int(toks[i]))

    assert gens[0] == solo_gen, "批内其它序列不应影响第 0 行的随机流"


def test_deterministic_reproducible_across_instances():
    vocab, n = _vocab()
    spec = _cfg(temperature=1.0, ban_leading_punct=False,
                seq_seed=99, deterministic=True)
    logits = torch.randn(n)

    out = []
    for _ in range(2):
        sp = Sampler(spec, vocab, n)
        gen = []
        for _ in range(3):
            gen.append(sp.logits_to_token(logits, gen))
        out.append(gen)
    assert out[0] == out[1]


def test_deterministic_requires_a_seed():
    vocab, n = _vocab()
    with pytest.raises(ValueError, match="deterministic"):
        Sampler(_cfg(temperature=1.0, deterministic=True), vocab, n)
