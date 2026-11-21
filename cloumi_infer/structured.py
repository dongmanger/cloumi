"""结构化输出约束（constrained decoding）。

对标 DeepInfer 的 structured outputs：把生成限制在 regex / JSON Schema / EBNF
文法之内。三条约束共用一套「字节级自动机 + token trie」底座：

    spec -> 自动机（NFA 或 JSON 下推自动机）
         -> 由 vocab 的 token 字节建 trie
         -> 每步 DFS 出「还能继续」的 token，屏蔽其余 logits

设计取舍（与框架其余部分一致：不支持的结构显式报错，不静默降级）：

- 自动机工作在 **字节** 层。HF BPE 的单个 token 可能只是某个 UTF-8 字符的
  一部分，只有字节才能无损表达；``"."`` 按「一个 UTF-8 字符」编译。
- 字符类 ``[...]`` 按单字节解释，适合 ASCII；中文等宽字符请用字面量。
- regex 不支持环视/反向引用；EBNF 不支持递归规则（需要递归结构请用 JSON
  Schema）；JSON Schema 只支持下列关键字，其余（anyOf/oneOf/$ref/pattern 等）
  直接抛 ``NotImplementedError``。
- EOS 只在「当前文本已是合法完整输出」时才允许，避免提前截断。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import torch

from .tokenizer import token_bytes

# NFA 的「任意字节」转移键（0-255 之外，避免与真实字节冲突）
_ANY = 256
_ALL_BYTES = frozenset(range(256))
_WS = frozenset(b" \t\r\n")
_DIGITS = frozenset(b"0123456789")
_WORD = frozenset(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_SPACE = frozenset(b" \t\r\n\f\v")
_NUM_CHARS = frozenset(b"0123456789+-.eE")
_HEX = frozenset(b"0123456789abcdefABCDEF")

_NUM_FULL = re.compile(rb"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$")
_INT_FULL = re.compile(rb"-?(0|[1-9]\d*)$")
_NUM_PREFIX = re.compile(rb"-?(\d+)?(\.\d*)?([eE][+-]?\d*)?$")

_ESCAPE_SIMPLE = {
    "n": b"\n", "t": b"\t", "r": b"\r", "f": b"\x0c", "v": b"\x0b",
    "0": b"\x00", "a": b"\x07", "b": b"\x08",
}


class StructuredError(ValueError):
    """约束描述非法（语法错、不支持的关键字等）。"""


# --------------------------------------------------------------------- NFA


class _NFA:
    """字节级 NFA；状态是闭包后的状态集合（frozenset[int]）。

    Thompson 构造的片段每个转移只消耗一个字节，闭包在 ``initial``/``step``
    里惰性计算，避免预展开成 2^n 个 DFA 状态。状态可 hash，因此 trie DFS
    的 (状态, 字节) 结果能缓存。
    """

    def __init__(self, trans, eps, start, accepts):
        self.trans = trans          # list[dict[int, set[int]]]
        self.eps = eps              # list[set[int]]
        self._start = start
        self.accepts = frozenset(accepts)
        self._closure_cache = {}
        self._step_cache = {}

    def start(self):
        return self.initial()

    def initial(self):
        return self._closure(frozenset((self._start,)))

    def _closure(self, states):
        hit = self._closure_cache.get(states)
        if hit is not None:
            return hit
        stack = list(states)
        seen = set(states)
        while stack:
            s = stack.pop()
            for t in self.eps[s]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        out = frozenset(seen)
        self._closure_cache[states] = out
        return out

    def step(self, states, byte: int):
        key = (states, byte)
        if key in self._step_cache:
            return self._step_cache[key]
        nxt = set()
        for s in states:
            tr = self.trans[s]
            nxt.update(tr.get(byte, ()))
            nxt.update(tr.get(_ANY, ()))
        out = self._closure(frozenset(nxt)) if nxt else None
        if len(self._step_cache) > 200000:
            self._step_cache.clear()
        self._step_cache[key] = out
        return out

    def accepting(self, states) -> bool:
        return not self.accepts.isdisjoint(states)

    def cache_key(self, states):
        """用于缓存「该状态下允许的 token 集」的键（NFA 状态本身即可 hash）。"""
        return states

    def try_skip(self, states, bs: bytes):
        """字节串快进：NFA 没有可证明的等价钱跳过，统一返回 None。"""
        return None


class _NfaBuilder:
    """Thompson 构造：AST 节点编译成单出口片段 (start, end)。"""

    def __init__(self):
        self.trans = []
        self.eps = []

    def _new(self) -> int:
        self.trans.append({})
        self.eps.append(set())
        return len(self.trans) - 1

    def _edge(self, a: int, b: int, byte: int) -> None:
        self.trans[a].setdefault(byte, set()).add(b)

    def _eps(self, a: int, b: int) -> None:
        self.eps[a].add(b)

    def _concat(self, a, b):
        self._eps(a[1], b[0])
        return (a[0], b[1])

    def _union(self, frags):
        if len(frags) == 1:
            return frags[0]
        s, e = self._new(), self._new()
        for f in frags:
            self._eps(s, f[0])
            self._eps(f[1], e)
        return (s, e)

    def _star(self, f):
        s, e = self._new(), self._new()
        for a, b in ((s, f[0]), (s, e), (f[1], f[0]), (f[1], e)):
            self._eps(a, b)
        return (s, e)

    def _plus(self, f):
        s, e = self._new(), self._new()
        self._eps(s, f[0])
        self._eps(f[1], f[0])
        self._eps(f[1], e)
        return (s, e)

    def _opt(self, f):
        s, e = self._new(), self._new()
        self._eps(s, f[0])
        self._eps(s, e)
        self._eps(f[1], e)
        return (s, e)

    def _bytes(self, bs: bytes):
        if not bs:
            s = self._new()
            return (s, s)
        frag = None
        for b in bs:
            s, e = self._new(), self._new()
            self._edge(s, e, b)
            frag = (s, e) if frag is None else self._concat(frag, (s, e))
        return frag

    def _anychar(self):
        """一个 UTF-8 字符（ASCII 可打印 + 2/3/4 字节序列）。"""
        s, e = self._new(), self._new()
        for b in range(0x20, 0x7F):
            self._edge(s, e, b)
        self._edge(s, e, 0x09)
        for lo, hi, cont in ((0xC2, 0xDF, 1), (0xE0, 0xEF, 2), (0xF0, 0xF4, 3)):
            head = self._new()
            cur = head
            for _ in range(cont):
                nxt = self._new()
                for b in range(0x80, 0xC0):
                    self._edge(cur, nxt, b)
                cur = nxt
            for b in range(lo, hi + 1):
                self._edge(s, head, b)
            self._eps(cur, e)
        return (s, e)

    def build(self, node):
        kind = node[0]
        if kind == "eps":
            s = self._new()
            return (s, s)
        if kind == "bytes":
            return self._bytes(node[1])
        if kind == "class":
            s, e = self._new(), self._new()
            for b in node[1]:
                self._edge(s, e, b)
            return (s, e)
        if kind == "anychar":
            return self._anychar()
        if kind == "seq":
            frag = None
            for child in node[1]:
                f = self.build(child)
                frag = f if frag is None else self._concat(frag, f)
            return frag or self._bytes(b"")
        if kind == "alt":
            return self._union([self.build(c) for c in node[1]])
        if kind == "rep":
            _, child, lo, hi = node
            frag = None
            for _ in range(lo):
                f = self.build(child)
                frag = f if frag is None else self._concat(frag, f)
            if hi is None:
                tail = self._star(self.build(child))
                frag = tail if frag is None else self._concat(frag, tail)
            else:
                for _ in range(hi - lo):
                    f = self._opt(self.build(child))
                    frag = f if frag is None else self._concat(frag, f)
            return frag or self._bytes(b"")
        raise StructuredError(f"未知 AST 节点 {kind}")

    def finish(self, frag) -> _NFA:
        return _NFA(self.trans, self.eps, frag[0], (frag[1],))


# ------------------------------------------------------------------- regex


def _escape_bytes(ch: str) -> bytes:
    """转义字符 -> 字面字节；支撑 \\n \\t \\xHH \\uHHHH 等。"""
    if ch in _ESCAPE_SIMPLE:
        return _ESCAPE_SIMPLE[ch]
    return ch.encode("utf-8")


def _escape_class(ch: str):
    """字符类里的预定义类；返回字节集合，None 表示按字面量。"""
    if ch == "d":
        return _DIGITS
    if ch == "D":
        return _ALL_BYTES - _DIGITS
    if ch == "w":
        return _WORD
    if ch == "W":
        return _ALL_BYTES - _WORD
    if ch == "s":
        return _SPACE
    if ch == "S":
        return _ALL_BYTES - _SPACE
    return None


class _RegexParser:
    """正则 -> AST。支持 | () [] . * + ? {m,n} 与转义，不支持环视/反向引用。"""

    def __init__(self, pattern: str):
        self.pat = pattern
        self.i = 0

    def parse(self):
        node = self._alt()
        if self.i != len(self.pat):
            raise StructuredError(f"regex 在第 {self.i} 字符处多余：{self.pat[self.i]!r}")
        return node

    def _peek(self):
        return self.pat[self.i] if self.i < len(self.pat) else None

    def _alt(self):
        parts = [self._seq()]
        while self._peek() == "|":
            self.i += 1
            parts.append(self._seq())
        return parts[0] if len(parts) == 1 else ("alt", parts)

    def _seq(self):
        parts = []
        while self.i < len(self.pat) and self.pat[self.i] not in "|)":
            parts.append(self._rep())
        if not parts:
            return ("eps",)
        return parts[0] if len(parts) == 1 else ("seq", parts)

    def _rep(self):
        node = self._atom()
        while True:
            c = self._peek()
            if c == "*":
                self.i += 1
                node = ("rep", node, 0, None)
            elif c == "+":
                self.i += 1
                node = ("rep", node, 1, None)
            elif c == "?":
                self.i += 1
                node = ("rep", node, 0, 1)
            elif c == "{":
                lo, hi = self._bounds()
                node = ("rep", node, lo, hi)
            else:
                return node

    def _bounds(self):
        start = self.i
        m = re.match(r"\{(\d+)(,(\d*)?)?\}", self.pat[start:])
        if not m:
            raise StructuredError(f"非法重复量词：{self.pat[start:start + 12]!r}")
        self.i += m.end()
        lo = int(m.group(1))
        if m.group(2) is None:
            return lo, lo
        hi = None if m.group(3) in (None, "") else int(m.group(3))
        if hi is not None and hi < lo:
            raise StructuredError(f"重复量词上下界颠倒：{m.group(0)}")
        return lo, hi

    def _atom(self):
        c = self._peek()
        if c is None:
            return ("eps",)
        if c == "(":
            if self.pat.startswith("(?", self.i):
                raise StructuredError("不支持环视/命名分组 (?...)")
            self.i += 1
            node = self._alt()
            if self._peek() != ")":
                raise StructuredError("regex 括号未闭合")
            self.i += 1
            return node
        if c == "[":
            return self._charclass()
        if c == ".":
            self.i += 1
            return ("anychar",)
        if c == "\\":
            return self._escape(in_class=False)
        if c in "^$":
            self.i += 1
            return ("eps",)          # 整串匹配，锚点无额外语义
        self.i += 1
        return ("bytes", c.encode("utf-8"))

    def _charclass(self):
        self.i += 1                  # [
        negate = False
        if self._peek() == "^":
            negate = True
            self.i += 1
        items = set()
        first = True
        while True:
            c = self._peek()
            if c is None:
                raise StructuredError("字符类未闭合")
            if c == "]" and not first:
                self.i += 1
                break
            first = False
            if c == "\\":
                node = self._escape(in_class=True)
                if node[0] != "class":
                    items.update(node[1])
                else:
                    items |= node[1]
                continue
            # 范围 a-z
            if self.i + 2 < len(self.pat) and self.pat[self.i + 1] == "-" \
                    and self.pat[self.i + 2] != "]":
                lo, hi = ord(c), ord(self.pat[self.i + 2])
                if lo > hi:
                    raise StructuredError(f"字符类范围颠倒：{c}-{self.pat[self.i + 2]}")
                items.update(range(lo, hi + 1))
                self.i += 3
                continue
            self.i += 1
            bs = c.encode("utf-8")
            if len(bs) != 1:
                raise StructuredError("字符类只支持 ASCII 单字节，宽字符请用字面量或 '.'")
            items.update(bs)
        if negate:
            items = set(_ALL_BYTES) - items
        return ("class", frozenset(items))

    def _escape(self, in_class: bool):
        self.i += 1                  # backslash
        c = self._peek()
        if c is None:
            raise StructuredError("regex 以孤立反斜杠结尾")
        self.i += 1
        if c == "x":
            hexs = self.pat[self.i:self.i + 2]
            if len(hexs) != 2 or any(ch not in "0123456789abcdefABCDEF" for ch in hexs):
                raise StructuredError("\\x 需要两位十六进制")
            self.i += 2
            return ("bytes", bytes([int(hexs, 16)]))
        if c == "u":
            hexs = self.pat[self.i:self.i + 4]
            if len(hexs) != 4 or any(ch not in "0123456789abcdefABCDEF" for ch in hexs):
                raise StructuredError("\\u 需要四位十六进制")
            self.i += 4
            return ("bytes", chr(int(hexs, 16)).encode("utf-8"))
        if c == "b":
            raise StructuredError("\\b 语义有歧义（词边界/退格），请改用字面量")
        if in_class:
            cls = _escape_class(c)
            if cls is not None:
                return ("class", cls)
            return ("bytes", _escape_bytes(c))
        cls = _escape_class(c)
        if cls is not None:
            return ("class", cls)
        return ("bytes", _escape_bytes(c))


def compile_regex(pattern: str) -> _NFA:
    """把正则编译成字节级 NFA。"""
    if not isinstance(pattern, str):
        raise StructuredError("regex 的 pattern 必须是字符串")
    ast = _RegexParser(pattern).parse()
    b = _NfaBuilder()
    return b.finish(b.build(ast))


# -------------------------------------------------------------------- EBNF


class _EbnfParser:
    """EBNF -> AST（第一条规则是起始规则）。

    语法::

        rule    = ident '=' expr ';'
        expr    = term { '|' term }
        term    = factor { factor }
        factor  = primary [ '*' | '+' | '?' ]
        primary = "字面量" | '字面量' | '[' 字符类 ']' | '{' expr '}' | '(' expr ')' | ident

    ``(...)`` 分组、``{...}`` 重复 0+；可选组写 ``( ... )?``；
    ``[...]`` 固定为字符类（与正则一致）。规则引用会被内联，递归文法报错。
    """

    _IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")

    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.rules = {}
        self.first = None

    # ---- 词法辅助 ----

    def _skip(self):
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch.isspace():
                self.i += 1
                continue
            if self.text.startswith("(*", self.i):
                end = self.text.find("*)", self.i + 2)
                if end < 0:
                    raise StructuredError("EBNF 注释 (* 未闭合")
                self.i = end + 2
                continue
            return

    def _peek(self):
        self._skip()
        return self.text[self.i] if self.i < len(self.text) else None

    def _take(self, ch: str) -> bool:
        if self._peek() == ch:
            self.i += 1
            return True
        return False

    def _ident(self):
        self._skip()
        m = self._IDENT.match(self.text, self.i)
        if not m:
            raise StructuredError(f"EBNF 需要标识符（位置 {self.i}）")
        self.i = m.end()
        return m.group(0)

    # ---- 语法 ----

    def parse(self):
        while True:
            if self._peek() is None:
                break
            name = self._ident()
            if not self._take("="):
                raise StructuredError(f"EBNF 规则 {name} 后缺少 '='")
            node = self._expr()
            if not self._take(";"):
                raise StructuredError(f"EBNF 规则 {name} 后缺少 ';'")
            if name in self.rules:
                raise StructuredError(f"EBNF 规则重复定义：{name}")
            self.rules[name] = node
            if self.first is None:
                self.first = name
        if self.first is None:
            raise StructuredError("EBNF 未定义任何规则")
        return self._inline(self.rules[self.first], frozenset())

    def _expr(self):
        parts = [self._term()]
        while self._take("|"):
            parts.append(self._term())
        return parts[0] if len(parts) == 1 else ("alt", parts)

    def _term(self):
        parts = []
        while True:
            c = self._peek()
            if c is None or c in "|;)" :
                break
            parts.append(self._factor())
        if not parts:
            return ("eps",)
        return parts[0] if len(parts) == 1 else ("seq", parts)

    def _factor(self):
        node = self._primary()
        while True:
            c = self._peek()
            if c == "*":
                self.i += 1
                node = ("rep", node, 0, None)
            elif c == "+":
                self.i += 1
                node = ("rep", node, 1, None)
            elif c == "?":
                self.i += 1
                node = ("rep", node, 0, 1)
            else:
                return node

    def _primary(self):
        c = self._peek()
        if c in ('"', "'"):
            return ("bytes", self._literal())
        if c == "[":
            return self._class()
        if c == "{":
            self.i += 1
            node = self._expr()
            if not self._take("}"):
                raise StructuredError("EBNF { 未闭合")
            return ("rep", node, 0, None)
        if c == "(":
            self.i += 1
            node = self._expr()
            if not self._take(")"):
                raise StructuredError("EBNF ( 未闭合")
            return node
        if c is None:
            raise StructuredError("EBNF 表达式意外结束")
        return ("ref", self._ident())

    def _literal(self) -> bytes:
        quote = self.text[self.i]
        self.i += 1
        out = bytearray()
        while True:
            if self.i >= len(self.text):
                raise StructuredError("EBNF 字面量未闭合")
            ch = self.text[self.i]
            self.i += 1
            if ch == quote:
                return bytes(out)
            if ch == "\\":
                if self.i >= len(self.text):
                    raise StructuredError("EBNF 字面量以孤立反斜杠结尾")
                out += _escape_bytes(self.text[self.i])
                self.i += 1
            else:
                out += ch.encode("utf-8")

    def _class(self):
        start = self.i
        depth = 0
        while self.i < len(self.text):
            ch = self.text[self.i]
            if ch == "\\":
                self.i += 2
                continue
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    body = self.text[start:self.i]
                    break
            self.i += 1
        else:
            raise StructuredError("EBNF 字符类未闭合")
        if self.text[start + 1:start + 2] in (" ", "("):
            raise StructuredError("EBNF 的 [...] 固定为字符类；可选组请写 ( ... )?")
        sub = _RegexParser(body)
        return sub._charclass()

    def _inline(self, node, visiting):
        kind = node[0]
        if kind == "ref":
            name = node[1]
            if name in visiting:
                raise StructuredError(f"EBNF 不支持递归规则：{name}（需要递归请用 JSON Schema）")
            if name not in self.rules:
                raise StructuredError(f"EBNF 引用了未定义规则：{name}")
            return self._inline(self.rules[name], visiting | {name})
        if kind == "seq":
            return ("seq", [self._inline(c, visiting) for c in node[1]])
        if kind == "alt":
            return ("alt", [self._inline(c, visiting) for c in node[1]])
        if kind == "rep":
            return ("rep", self._inline(node[1], visiting), node[2], node[3])
        return node


def compile_grammar(text: str) -> _NFA:
    """把 EBNF 文法编译成字节级 NFA（第一条规则为起始）。"""
    if not isinstance(text, str):
        raise StructuredError("grammar 必须是字符串")
    ast = _EbnfParser(text).parse()
    b = _NfaBuilder()
    return b.finish(b.build(ast))


# ---------------------------------------------------------- JSON Schema

_SUPPORTED = {
    "type", "enum", "const", "properties", "required", "additionalProperties",
    "items", "minItems", "maxItems", "minLength", "maxLength",
}
_IGNORED = {
    "description", "title", "default", "$schema", "$id", "$comment", "examples",
    "deprecated", "readOnly", "writeOnly", "name", "strict",
}
_UNSET = object()
_EMPTY_ID = 0             # 空 schema（任意 JSON 值）
_FORBID = -2              # additionalProperties: false


@dataclass(frozen=True)
class _JSchema:
    types: frozenset
    enum: Optional[tuple] = None
    props: tuple = ()
    required: frozenset = frozenset()
    additional: int = _EMPTY_ID
    items: int = _EMPTY_ID
    min_items: int = 0
    max_items: Optional[int] = None
    min_len: int = 0
    max_len: Optional[int] = None

    @property
    def integer_only(self) -> bool:
        return "integer" in self.types and "number" not in self.types


class _SchemaRegistry:
    """JSON Schema -> 内部 _JSchema（可 hash，供状态缓存）。"""

    def __init__(self):
        self.schemas = []
        self._by_key = {}
        self._empty = self._add(_JSchema(frozenset(
            {"object", "array", "string", "number", "boolean", "null"})))

    def _add(self, sc: _JSchema) -> int:
        self.schemas.append(sc)
        return len(self.schemas) - 1

    def get(self, sid: int) -> _JSchema:
        return self.schemas[sid]

    def compile(self, raw) -> int:
        if raw is True or raw is None:
            return _EMPTY_ID
        if raw is False:
            raise StructuredError("schema 为 false 表示不可满足，无法约束解码")
        if not isinstance(raw, dict):
            raise StructuredError(f"schema 必须是对象，收到 {type(raw).__name__}")
        unknown = set(raw) - _SUPPORTED - _IGNORED
        if unknown:
            raise NotImplementedError(
                f"JSON Schema 暂不支持关键字：{sorted(unknown)}；"
                f"已支持 {sorted(_SUPPORTED)}")
        key = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        if key in self._by_key:
            return self._by_key[key]

        const = raw.get("const", _UNSET)
        enum = raw.get("enum")
        enum_b = None
        if const is not _UNSET:
            values = [const]
        elif enum is not None:
            values = list(enum)
            if not values:
                raise StructuredError("enum 不能为空")
        else:
            values = None
        if values is not None:
            texts = []
            for v in values:
                if isinstance(v, (dict, list)):
                    raise NotImplementedError("enum/const 仅支持标量值")
                texts.append(json.dumps(v, ensure_ascii=False,
                                        separators=(",", ":")).encode("utf-8"))
            enum_b = tuple(dict.fromkeys(texts))

        types = self._types(raw)
        prop_pairs = tuple(sorted(
            (str(k), self.compile(v))
            for k, v in (raw.get("properties") or {}).items()))
        required = frozenset(str(k) for k in (raw.get("required") or []))
        ap = raw.get("additionalProperties", True)
        if ap is False:
            additional = _FORBID
        elif ap is True:
            additional = _EMPTY_ID
        else:
            additional = self.compile(ap)
        items = self.compile(raw.get("items", True))
        sid = self._add(_JSchema(
            types=types,
            enum=enum_b,
            props=prop_pairs,
            required=required,
            additional=additional,
            items=items,
            min_items=int(raw.get("minItems", 0) or 0),
            max_items=None if raw.get("maxItems") is None else int(raw["maxItems"]),
            min_len=int(raw.get("minLength", 0) or 0),
            max_len=None if raw.get("maxLength") is None else int(raw["maxLength"]),
        ))
        self._by_key[key] = sid
        return sid

    @staticmethod
    def _types(raw) -> frozenset:
        allowed = {"object", "array", "string", "number", "integer", "boolean", "null"}
        t = raw.get("type")
        if t is None:
            if any(k in raw for k in ("properties", "required", "additionalProperties")):
                return frozenset({"object"})
            if any(k in raw for k in ("items", "minItems", "maxItems")):
                return frozenset({"array"})
            return frozenset(allowed)
        types = frozenset([t] if isinstance(t, str) else t)
        bad = types - allowed
        if bad:
            raise StructuredError(f"未知 JSON 类型：{sorted(bad)}")
        return types


@dataclass(frozen=True)
class _Frame:
    kind: str                  # root / obj / arr
    schema: int
    stage: str
    lex: str = ""              # "" / string / number / literal / enum
    child: int = -1            # 对象成员生效的 schema id；-1 表示无
    key: str = ""
    seen: tuple = ()
    count: int = 0
    buf: bytes = b""
    esc: int = 0
    cands: tuple = ()


def _decode_str(raw: bytes):
    try:
        return json.loads(b'"' + raw + b'"')
    except Exception:
        return None


class _JsonMachine:
    """字符级 JSON 下推自动机：状态是不可变的帧栈。

    只要 ``step`` 不返回 None，当前文本就是某个合法 JSON 文档的前缀；
    ``accepting`` 表示当前文本已完整且满足 schema。
    """

    def __init__(self, reg: _SchemaRegistry, root_id: int):
        self.reg = reg
        self.root_id = root_id
        self._step_cache = {}

    # ---- 对外 ----

    def start(self):
        return (_Frame("root", self.root_id, "value"),)

    def accepting(self, stack) -> bool:
        return len(stack) == 1 and stack[0].stage == "done"

    def cache_key(self, stack):
        """缓存键：把字符串内容里的 buf 折叠成长度类别。

        字符串中每个字符都会让 buf 变化，若直接用栈当键，缓存永远 miss；
        而「允许哪些 token」只取决于是否仍在字符串内（min/maxLength 在闭合时
        才校验），因此折叠 buf 不改变候选集，只影响缓存命中率。
        """
        out = []
        for f in stack:
            if f.lex == "string" and f.buf:
                sc = self.reg.get(f.schema)
                tag = b"#" * min(len(f.buf), sc.min_len)
                if sc.max_len is not None and len(f.buf) > sc.max_len:
                    tag += b"+"
                out.append(replace(f, buf=tag))
            else:
                out.append(f)
        return tuple(out)

    def try_skip(self, stack, bs: bytes):
        """整段普通字节快进（字符串内容专用）。

        当前处于「未转义的字符串内容」且 bs 不含引号 / 反斜杠 / 控制字符时，
        追加这段字节一定合法，直接返回新状态；否则返回 None 让调用方逐字节 step。
        这是宽 schema（任意字符串）下避免每步全词表逐字节推进的关键。
        """
        f = stack[-1]
        if f.lex != "string" or f.esc != 0:
            return None
        for b in bs:
            if b < 0x20 or b == 0x22 or b == 0x5C:
                return None
        return self._top(stack, buf=f.buf + bs)

    def step(self, stack, byte: int):
        key = (stack, byte)
        if key in self._step_cache:
            return self._step_cache[key]
        out = self._step(stack, byte)
        if len(self._step_cache) > 200000:
            self._step_cache.clear()
        self._step_cache[key] = out
        return out

    # ---- 内部 ----

    def _top(self, stack, **kw):
        return stack[:-1] + (replace(stack[-1], **kw),)

    def _value_schema(self, f) -> int:
        """当前值位置生效的 schema：对象成员看 child，数组元素看 items。"""
        if f.stage != "value":
            return f.schema
        if f.kind == "obj" and f.child >= 0:
            return f.child
        if f.kind == "arr":
            return self.reg.get(f.schema).items
        return f.schema

    def _step(self, stack, b: int):
        f = stack[-1]
        if f.lex:
            return self._lex(stack, f, b)
        if b in _WS:                       # 结构位置的空白
            return stack
        st = f.stage
        if st in ("value", "value_or_end"):
            if st == "value_or_end" and b == 0x5D:       # ]
                return self._close(stack)
            if st == "value_or_end":
                sc = self.reg.get(f.schema)
                if sc.max_items is not None and f.count >= sc.max_items:
                    return None
            return self._value(stack, f, b)
        if st == "key_or_end":
            if b == 0x7D:                  # }
                return self._close(stack)
            if b == 0x22:
                return self._top(stack, stage="key", lex="string", buf=b"", esc=0)
            return None
        if st == "colon":
            if b != 0x3A:                  # :
                return None
            return self._top(stack, stage="value")
        if st == "comma_or_end":
            if f.kind == "obj":
                if b == 0x2C:
                    return self._top(stack, stage="key_or_end")
                if b == 0x7D:
                    return self._close(stack)
                return None
            if b == 0x2C:
                sc = self.reg.get(f.schema)
                if sc.max_items is not None and f.count >= sc.max_items:
                    return None
                return self._top(stack, stage="value_or_end")
            if b == 0x5D:
                return self._close(stack)
            return None
        return None                        # done 之后只允许空白

    def _value(self, stack, f, b):
        sc = self.reg.get(self._value_schema(f))
        if sc.enum is not None:
            cands = tuple(c for c in sc.enum if c[:1] == bytes((b,)))
            if not cands:
                return None
            return self._top(stack, lex="enum", buf=bytes((b,)), cands=cands)
        t = sc.types
        if b == 0x7B:                      # {
            if "object" not in t:
                return None
            return stack + (_Frame("obj", f.schema, "key_or_end"),)
        if b == 0x5B:                      # [
            if "array" not in t:
                return None
            return stack + (_Frame("arr", f.schema, "value_or_end"),)
        if b == 0x22:                      # "
            if "string" not in t:
                return None
            return self._top(stack, lex="string", buf=b"", esc=0)
        if b == 0x2D or 0x30 <= b <= 0x39:
            if not (t & {"number", "integer"}):
                return None
            return self._top(stack, lex="number", buf=bytes((b,)))
        if b == 0x74 and "boolean" in t:
            return self._top(stack, lex="literal", buf=b"t", cands=(b"true",))
        if b == 0x66 and "boolean" in t:
            return self._top(stack, lex="literal", buf=b"f", cands=(b"false",))
        if b == 0x6E and "null" in t:
            return self._top(stack, lex="literal", buf=b"n", cands=(b"null",))
        return None

    def _lex(self, stack, f, b: int):
        if f.lex == "string":
            if f.esc == 0:
                if b == 0x5C:              # backslash
                    return self._top(stack, buf=f.buf + b"\\", esc=1)
                if b == 0x22:              # closing quote
                    return self._scalar_done(self._top(stack, lex="", esc=0))
                if b < 0x20:
                    return None
                return self._top(stack, buf=f.buf + bytes((b,)))
            if f.esc == 1:
                if b == 0x75:              # \u
                    return self._top(stack, buf=f.buf + b"u", esc=2)
                if b in b'"\\/bfnrt':
                    return self._top(stack, buf=f.buf + bytes((b,)), esc=0)
                return None
            if b not in _HEX:
                return None
            esc = f.esc + 1
            return self._top(stack, buf=f.buf + bytes((b,)), esc=0 if esc == 6 else esc)

        if f.lex == "number":
            if b in _NUM_CHARS:
                new = f.buf + bytes((b,))
                if not _NUM_PREFIX.match(new):
                    return None
                return self._top(stack, buf=new)
            if not self._number_ok(f):
                return None
            nxt = self._value_done(self._top(stack, lex="", buf=b""))
            return None if nxt is None else self.step(nxt, b)

        if f.lex == "literal":
            new = f.buf + bytes((b,))
            hit = [c for c in f.cands if c.startswith(new)]
            if not hit:
                return None
            if new in hit:
                return self._value_done(self._top(stack, lex="", buf=b""))
            return self._top(stack, buf=new, cands=tuple(hit))

        if f.lex == "enum":
            new = f.buf + bytes((b,))
            hit = tuple(c for c in f.cands if c.startswith(new))
            if hit:
                if new in hit and not any(len(c) > len(new) for c in hit):
                    return self._value_done(self._top(stack, lex="", buf=b""))
                return self._top(stack, buf=new, cands=hit)
            if f.buf not in f.cands:
                return None
            nxt = self._value_done(self._top(stack, lex="", buf=b""))
            return None if nxt is None else self.step(nxt, b)
        return None

    def _number_ok(self, f) -> bool:
        if not _NUM_FULL.match(f.buf):
            return False
        if self.reg.get(self._value_schema(f)).integer_only:
            return bool(_INT_FULL.match(f.buf))
        return True

    def _scalar_done(self, stack):
        f = stack[-1]
        if f.stage == "key":
            key = _decode_str(f.buf)
            if key is None:
                return None
            sc = self.reg.get(f.schema)
            props = dict(sc.props)
            if key in props:
                child = props[key]
            elif sc.additional == _FORBID:
                return None
            else:
                child = sc.additional
            seen = f.seen + ((key,) if key not in f.seen else ())
            return stack[:-1] + (replace(f, stage="colon", key=key, child=child,
                                         seen=seen, lex="", buf=b""),)
        if f.stage == "value":
            sc = self.reg.get(self._value_schema(f))
            if sc.types & {"string"}:
                text = _decode_str(f.buf)
                if text is None:
                    return None
                if len(text) < sc.min_len or (sc.max_len is not None and len(text) > sc.max_len):
                    return None
            return self._value_done(stack)
        return None

    def _value_done(self, stack):
        f = stack[-1]
        if f.stage == "value":
            if f.kind == "root":
                return (replace(f, stage="done", lex="", buf=b""),)
            if f.kind == "obj":
                return self._top(stack, stage="comma_or_end", lex="", buf=b"")
            return self._top(stack, stage="comma_or_end", lex="", buf=b"",
                             count=f.count + 1)
        if f.stage == "key":
            return stack
        return None

    def _close(self, stack):
        f = stack[-1]
        sc = self.reg.get(f.schema)
        if f.kind == "obj":
            if not sc.required.issubset(set(f.seen)):
                return None
        else:
            if f.count < sc.min_items:
                return None
        parent = stack[-2]
        if parent.kind == "root":
            return (replace(parent, stage="done"),)
        if parent.kind == "obj":
            return stack[:-2] + (replace(parent, stage="comma_or_end"),)
        return stack[:-2] + (replace(parent, stage="comma_or_end",
                                     count=parent.count + 1),)


def compile_json_schema(schema) -> _JsonMachine:
    """把 JSON Schema 编译成字符级下推自动机。"""
    reg = _SchemaRegistry()
    return _JsonMachine(reg, reg.compile(schema))


# ---------------------------------------------------------------- 词表 trie

class _TokenTrie:
    """词表 -> 字节前缀树，用于在自动机状态上枚举「还能作为下一步的 token」。

    节点用两个等长平面列表存（child / terms），避免 15 万 token 时产生同样
    数量的 Python 对象；构建惰性，只有真正启用约束时才付出代价。
    """

    MAX_EXPAND = 1_500_000     # 单次状态展开的节点上限，防宽约束把解码卡死

    def __init__(self, vocab, vocab_size: int):
        self.vocab = vocab
        self.vocab_size = int(vocab_size)
        self.child = [{}]
        self.terms = [[]]
        self.built = False
        self._cache = {}

    def _build(self) -> None:
        for tok in range(self.vocab_size):
            try:
                bs = token_bytes(self.vocab, tok)
            except Exception:
                continue           # 词表实现不覆盖该 id（如扩展字符未落表）
            if not bs:
                continue           # 特殊 token / 空字节：结构化不负责放行
            node = 0
            for b in bs:
                nxt = self.child[node].get(b)
                if nxt is None:
                    nxt = len(self.child)
                    self.child[node][b] = nxt
                    self.child.append({})
                    self.terms.append([])
                node = nxt
            self.terms[node].append(tok)
        self.built = True

    def allowed(self, machine, state):
        """返回 state 下所有「整串推进后仍合法」的 token id（tuple）。

        只要 step 不返回 None，该字节串就是合法前缀；terminal 节点的 token
        全部放行，accepting 只决定是否额外允许 EOS。
        """
        ck = None
        try:
            ck = machine.cache_key(state)
            hit = self._cache.get(ck)
        except TypeError:          # 状态不可 hash 时放弃缓存
            ck, hit = None, None
        if hit is not None:
            return hit
        if not self.built:
            self._build()

        out = []
        stack = [(0, state)]
        expand = 0
        skip = getattr(machine, "try_skip", None)
        while stack:
            node, st = stack.pop()
            if self.terms[node]:
                out.extend(self.terms[node])
            edges = self.child[node]
            if not edges:
                continue
            expand += len(edges)
            if expand > self.MAX_EXPAND:
                raise StructuredError(
                    "结构化约束过宽：单步需展开超过 %d 个词表前缀，"
                    "请收紧 schema/regex，或换用更小的词表" % self.MAX_EXPAND)
            for b, nxt in edges.items():
                nst = skip(st, bytes((b,))) if skip is not None else None
                if nst is None:
                    nst = machine.step(st, b)
                if nst is not None:
                    stack.append((nxt, nst))

        toks = tuple(out)
        if ck is not None:
            if len(self._cache) >= 4096:
                self._cache.clear()
            self._cache[ck] = toks
        return toks


# ---------------------------------------------------------------- 对外约束

class StructuredConstraint:
    """把结构化规格绑定到具体词表：维护自动机状态并给出每步候选 token。

    用法（采样器内部）：
        c = build_constraint(spec, vocab, vocab_size)
        c.reset()
        keep = c.mask_logits(logits)      # False = 无合法 token
        c.accept(tok)                     # 采样后推进状态

    设计取舍：
    - 服务可用性优先：某一步候选为空时 mask 返回 False，由调用方强制 EOS，
      而不是抛错中断请求；
    - 模型输出非法 token（理论上被 mask 掉了）时标记 invalid，之后只允许 EOS，
      避免自动机状态污染。
    """

    EOS_ID = 3                 # 与 sampling.py 的 EOS 保持一致（避免循环导入）

    def __init__(self, spec, vocab, vocab_size: int, device=None):
        self.spec = spec
        self.vocab = vocab
        self.vocab_size = int(vocab_size)
        self.machine = _build_machine(spec)
        self.trie = _TokenTrie(vocab, vocab_size)
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.state = self.machine.start()
        self.invalid = False
        self._allowed = None

    def accept(self, tok: int) -> None:
        """把已采样的 token 推进到自动机（特殊 token 不占字节，直接忽略）。"""
        if tok == self.EOS_ID:
            return
        try:
            bs = token_bytes(self.vocab, tok)
        except Exception:
            bs = b""
        if not bs:
            return
        st = self.state
        for b in bs:
            st = self.machine.step(st, b)
            if st is None:
                self.invalid = True
                self.state = None
                self._allowed = None
                return
        self.state = st
        self._allowed = None

    def accepting(self) -> bool:
        return (not self.invalid) and self.machine.accepting(self.state)

    def allowed_tokens(self):
        if self._allowed is None:
            if self.invalid:
                self._allowed = (self.EOS_ID,)
            else:
                toks = self.trie.allowed(self.machine, self.state)
                if self.machine.accepting(self.state):
                    toks = toks + (self.EOS_ID,)
                self._allowed = toks
        return self._allowed

    def mask_logits(self, logits: torch.Tensor) -> bool:
        """就地屏蔽 logits 中不合法的 token；返回是否还有候选。"""
        allowed = self.allowed_tokens()
        n = int(logits.numel())
        ids = [t for t in allowed if 0 <= t < n]
        if not ids:
            return False
        keep = torch.zeros(n, dtype=torch.bool, device=logits.device)
        keep[ids] = True
        logits.masked_fill_(~keep, -float("inf"))
        return True

    def describe(self) -> str:
        return "%s(accepting=%s, invalid=%s, allowed=%d)" % (
            type(self.machine).__name__, self.accepting(), self.invalid,
            0 if self._allowed is None else len(self._allowed))


def _build_machine(spec):
    """把用户给的规格映射到三种自动机之一。"""
    if isinstance(spec, str):
        return compile_regex(spec)
    if not isinstance(spec, dict):
        raise StructuredError(
            "结构化约束必须是字符串或 dict，收到 %s" % type(spec).__name__)

    kind = str(spec.get("type") or "").strip().lower()
    if kind in ("", "regex"):
        pat = spec.get("pattern", spec.get("regex"))
        if not pat:
            raise StructuredError("regex 约束缺少 pattern 字段")
        return compile_regex(str(pat))
    if kind == "json_schema":
        raw = spec.get("json_schema", spec.get("schema"))
        if isinstance(raw, dict) and "schema" in raw:
            raw = raw["schema"]          # OpenAI: json_schema: {name, schema, strict}
        if raw is None:
            raise StructuredError("json_schema 约束缺少 schema 字段")
        return compile_json_schema(raw)
    if kind == "json_object":
        return compile_json_schema({"type": "object"})
    if kind in ("grammar", "ebnf"):
        text = spec.get("grammar", spec.get("ebnf", spec.get("value")))
        if not text:
            raise StructuredError("grammar 约束缺少 grammar 文本")
        return compile_grammar(str(text))
    raise StructuredError("未知结构化约束类型：%r" % kind)


def build_constraint(spec, vocab, vocab_size: int,
                     device=None) -> Optional[StructuredConstraint]:
    """按规格构建约束器；spec 为空时返回 None（表示不约束）。"""
    if not spec:
        return None
    return StructuredConstraint(spec, vocab, vocab_size, device=device)


__all__ = [
    "StructuredError",
    "StructuredConstraint",
    "build_constraint",
    "compile_regex",
    "compile_grammar",
    "compile_json_schema",
]
