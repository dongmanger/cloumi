"""Kernifer 协议层：控制标记词表 + 轨迹解析 + 状态机回放。

与 `kernifer.py`（纯状态机）分工：
    kernifer.py 只管「动作怎么改状态」，不认识文本；
    本模块把模型输出的控制标记文本翻译成动作序列，再回放成状态机。
这样协议格式变化只需改这里，状态机语义保持稳定。

标记语法见 Kernifer/DESIGN.md，词表绑定见 `SPECIALS` 的顺序（不可重排）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..tokenizer import BPEVocab, ByteVocab, ChineseVocab
from .kernifer import Kernifer

# 顺序固定，不要重排（特殊 token 的 id 按此顺序分配）。
# 这里是「标签前缀」而不是完整标记：协议里标签带属性
# （<step id=2 parent=1>、<|refute node=2|>），完整标记与数据字面不一致，
# 会被当普通文本切碎，控制标记等于没进模型。
SPECIALS = [
    "<|thread", "<|refute", "<|back", "<|ans",
    "<question", "<step", "</step",
    # 模仿人类推理的补充动作（追加在末尾，保持已有 id 不变）
    "<|commit", "<|uncommit", "<|verify", "<|switch",
    "<|suppress", "<|meta", "<chunk",
]

# 解析用：标签名 -> 动作类型
_TAGS = {
    "thread", "question", "step", "refute", "back", "ans", "commit",
    "uncommit", "verify", "switch", "suppress", "meta", "chunk",
}

_TAG_RE = re.compile(r"<(\|?/?[A-Za-z_]+)([^<>]*)>")
_ATTR_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s|]+)")
_THREAD_NAME_RE = re.compile(r"[A-Za-z_][\w-]*")


class KerniferVocab:
    """在基础词表（BPE/字节/字符）之上追加控制标记。

    不 import Nucleus：基础词表由调用方注入（只需要 size/encode/decode）。
    id 布局：0..base-1 = 原词表；base..base+len(extra)-1 = 补充字符；
    之后才是控制标记。补充字符排在控制标记之前，保证标记 id 只随 extra
    变化而不随字符顺序变化（save_meta 会记录绑定关系）。
    """

    def __init__(self, base_vocab, extra_chars=()):
        self.base = base_vocab
        base = int(base_vocab.size())
        self.extra_chars = list(extra_chars)
        self.extra_ids = {c: base + i for i, c in enumerate(self.extra_chars)}
        self._id2extra = {v: c for c, v in self.extra_ids.items()}
        sbase = base + len(self.extra_chars)
        self.special_ids = {s: sbase + i for i, s in enumerate(SPECIALS)}
        self._id2special = {v: k for k, v in self.special_ids.items()}
        self.vocab_size = sbase + len(SPECIALS)
        self._pattern = re.compile("(" + "|".join(
            re.escape(s) for s in sorted(SPECIALS, key=len, reverse=True)) + ")")

    # ---------- 加载 ----------
    @classmethod
    def load(cls, path, extra_chars=()):
        """从 .vocab.json 加载基础词表并包装。"""
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        kind = meta.get("type")
        if kind == "byte":
            base = ByteVocab.from_vocab_file(path)
        elif kind == "bpe":
            base = BPEVocab.from_vocab_file(path)
        else:
            base = ChineseVocab.from_vocab_file(path)
        return cls(base, extra_chars=extra_chars)

    def size(self):
        return self.vocab_size

    def base_size(self):
        return int(self.base.size())

    def special_id(self, name):
        """按标签名取 id（name 可写 'ans' / '<|ans' / '<|ans' 前缀）。"""
        if name in self.special_ids:
            return self.special_ids[name]
        bare = name.lstrip("<|")
        for key, idx in self.special_ids.items():
            if key.lstrip("<|") == bare:
                return idx
        raise KeyError(f"未知控制标记：{name}")

    def marker_ids(self):
        """控制标记 id 列表（约束解码白名单用）。"""
        return list(self.special_ids.values())

    def missing_chars(self, texts):
        """返回 texts 里基础词表缺失的字符（按首次出现顺序，去重）。"""
        seen, out = set(getattr(self.base, "char2idx", {}) or {}), []
        for t in texts:
            for ch in t:
                if ch not in seen:
                    seen.add(ch)
                    out.append(ch)
        return out

    # ---------- 编解码 ----------
    def encode(self, text):
        ids = []
        for part in self._pattern.split(text):
            if not part:
                continue
            sid = self.special_ids.get(part)
            if sid is not None:
                ids.append(sid)
                continue
            buf = []
            for ch in part:
                eid = self.extra_ids.get(ch)
                if eid is None:
                    buf.append(ch)
                else:
                    if buf:
                        ids.extend(self.base.encode("".join(buf)))
                        buf = []
                    ids.append(eid)
            if buf:
                ids.extend(self.base.encode("".join(buf)))
        return ids

    def decode(self, ids):
        out, buf = [], []
        for t in ids:
            if t in self._id2special:
                if buf:
                    out.append(self.base.decode(buf))
                    buf = []
                out.append(self._id2special[t])
            elif t in self._id2extra:
                if buf:
                    out.append(self.base.decode(buf))
                    buf = []
                out.append(self._id2extra[t])
            else:
                buf.append(t)
        if buf:
            out.append(self.base.decode(buf))
        return "".join(out)

    # ---------- 持久化 ----------
    def save_meta(self, path):
        """记录 id 绑定，推理端据此复用同一套标记 id。"""
        meta = {"base": self.base_size(), "extra_chars": self.extra_chars,
                "extra_ids": self.extra_ids, "specials": SPECIALS,
                "special_ids": self.special_ids, "vocab_size": self.vocab_size}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- 轨迹解析

@dataclass
class TraceAction:
    """一条协议动作。attrs 存标签属性，payload 是标签到下一个标签之间的文本。"""

    kind: str
    attrs: dict = field(default_factory=dict)
    payload: str = ""
    pos: int = 0

    def get(self, key, default=None):
        return self.attrs.get(key, default)


def _parse_attrs(raw):
    """解析标签属性：key=value 进 dict，裸词进 positional。"""
    raw = raw.strip()
    if raw.endswith("|"):
        raw = raw[:-1].rstrip()
    attrs, positional = {}, []
    pos = 0
    for m in _ATTR_RE.finditer(raw):
        attrs[m.group(1)] = m.group(2).strip("\"'")
        if m.start() > pos:
            positional.extend(raw[pos:m.start()].split())
        pos = m.end()
    positional.extend(raw[pos:].split())
    if positional:
        attrs["_pos"] = positional
    return attrs


def parse_trace(text):
    """把控制标记文本解析成动作序列（不执行）。

    容错策略：只有标签名在 `_TAGS` 内才被识别，正文里出现的 `<`（如 a < b）
    不会被误判；解析不了的属性留在 attrs["_pos"] 里。
    """
    matches = []
    for m in _TAG_RE.finditer(text):
        name = m.group(1).lstrip("|")
        closing = name.startswith("/")
        name = name.lstrip("/").lower()
        if name not in _TAGS:
            continue
        matches.append((m, name, closing))

    actions = []
    for i, (m, name, closing) in enumerate(matches):
        end = matches[i + 1][0].start() if i + 1 < len(matches) else len(text)
        payload = text[m.end():end].strip()
        if closing:
            # 协议里没有「结束 step」这个动作；训练语料会把 </step 当保留标记，
            # 模型也常把 <step 写成 </step，这里统一按 step 处理。
            if name != "step":
                if actions:
                    actions[-1].attrs.setdefault("_closed", True)
                continue
        actions.append(TraceAction(kind=name, attrs=_parse_attrs(m.group(2)),
                                   payload=payload, pos=m.start()))
    return actions


def trace_text(kern):
    """状态机 -> 控制标记文本（与 parse_trace 互逆，用于训练目标导出）。"""
    return kern.to_target()


# ---------------------------------------------------------------- 回放

@dataclass
class ReplayResult:
    kernifer: Kernifer
    id_map: dict            # 轨迹里的模型 id -> 状态机节点 id
    errors: list            # 逐条回放失败的动作（不中断回放）
    actions: list

    def __iter__(self):
        # 兼容 `kern, id_map = replay(...)` 的二元解包
        yield self.kernifer
        yield self.id_map

    @property
    def answer(self):
        """当前线程的答案（无则 None）。"""
        for a in self.kernifer.answers.values():
            return a
        return None


def _thread_name(act):
    pos = act.attrs.get("_pos") or []
    for cand in pos:
        if _THREAD_NAME_RE.fullmatch(cand):
            return cand
    name = act.attrs.get("name")
    if name:
        return name
    head = act.payload.split()
    if head and _THREAD_NAME_RE.fullmatch(head[0]):
        return head[0]
    return "main"


def replay(text, answer_delta=0.1):
    """解析轨迹并回放状态机。

    模型自己写的 `id` 与状态机自增 id 不一定一致，`id_map` 记录映射；
    `parent`/`node`/`to` 等引用一律先查映射，查不到才原样使用。
    单个动作失败只记入 errors，不中断整条轨迹（真实模型输出常有小错）。
    """
    actions = parse_trace(text)
    kern = Kernifer(answer_delta=answer_delta)
    id_map, errors = {}, []
    current = None

    def node_of(model_id, default=0):
        try:
            return id_map.get(int(model_id), default)
        except (TypeError, ValueError):
            return default

    for act in actions:
        kind = act.kind
        try:
            # ---- 线程 ----
            if kind == "thread":
                name = _thread_name(act)
                kern.add_thread(name, role=act.get("role", "prover"),
                                hypothesis=act.get("hypothesis", ""))
                current = name
                continue
            if current is None:
                current = kern.add_thread("main")

            # ---- 提问 / 分步 / 分块 ----
            if kind in ("question", "step"):
                pid = act.get("parent", 0)
                if pid in (None, 0, "0"):
                    parent = 0
                else:
                    parent = node_of(pid, None)
                    if parent is None:
                        # 引用了未声明的父节点：轨迹本身有错，跳过该节点并记录
                        raise KeyError(f"父节点无映射：{pid}")
                conf = float(act.get("conf", 1.0))
                nid = kern.add_node(current, act.payload, kind=kind,
                                    parent=parent, conf=conf)
                mid = act.get("id")
                if mid is not None:
                    try:
                        id_map[int(mid)] = nid
                    except (TypeError, ValueError):
                        pass
                continue
            if kind == "chunk":
                nid = kern.chunk(current, node_of(act.get("from"), 0),
                                 node_of(act.get("to"), 0), act.payload)
                mid = act.get("id")
                if mid is not None:
                    try:
                        id_map[int(mid)] = nid
                    except ValueError:
                        pass
                continue

            # ---- 答案槽 ----
            if kind == "ans":
                old = kern.answers.get(current)
                conf = float(act.get("conf", 0.5))
                verified = bool(act.get("verified", False))
                version = act.get("v")
                # 轨迹显式声明了更高版本，说明模型认为该答案应生效：
                # 抬高置信度以通过单调性约束，而不是让回放丢掉这条答案。
                if old is not None and version is not None:
                    if int(version) > old.version:
                        conf = max(conf, old.confidence + answer_delta + 0.01)
                src = kern.active_path(current)
                kern.commit_answer(current, act.payload, source=src[-1].id if src else 0,
                                   confidence=conf, verified=verified)
                continue

            # ---- 回溯 / 反驳 / 校验等引用节点的动作 ----
            if kind == "back":
                # 模型常把 to= 写成 node=（与 refute 同形），两者都接受
                raw_to = act.get("to") or act.get("node")
                target = node_of(raw_to, 0)
                if target == 0:
                    raise KeyError(f"回溯目标无映射：{raw_to}")
                kern.back(current, target)
                continue
            if kind == "refute":
                target = node_of(act.get("node"), 0)
                node = kern.nodes.get(target)
                if node is None:
                    raise KeyError(f"反驳目标不存在：{act.get('node')}")
                refuter = current
                if not kern.can_see(refuter, node.thread):
                    refuter = node.thread
                kern.refute(refuter, target, act.payload)
                continue
            if kind in ("commit", "uncommit", "suppress"):
                target = node_of(act.get("node"), 0)
                if target not in kern.nodes:
                    raise KeyError(f"节点不存在：{act.get('node')}")
                if kind == "commit":
                    kern.commit(current, target)
                elif kind == "suppress":
                    kern.suppress(current, target)
                else:
                    kern.nodes[target].committed = False
                    kern.events.append(("uncommit", kern.nodes[target].thread, target))
                continue
            if kind == "verify":
                target = node_of(act.get("node"), 0)
                node = kern.nodes.get(target)
                if node is None:
                    raise KeyError(f"校验目标不存在：{act.get('node')}")
                ok = not act.payload.lower().startswith(("fail", "false", "no", "错误"))
                actual = act.payload or None
                kern.verify(node.thread, target, via=act.get("via", "inverse"),
                            ok=ok, actual=actual)
                continue
            if kind == "switch":
                kern.switch(current, act.get("to", ""), act.get("reason", "stuck"))
                continue
            if kind == "meta":
                kern.meta(current, act.get("verdict", ""))
                continue
        except Exception as exc:                      # noqa: BLE001 - 回放容错
            errors.append({"kind": kind, "pos": act.pos, "error": repr(exc)})

    return ReplayResult(kernifer=kern, id_map=id_map, errors=errors,
                        actions=actions)


def parse_answer(text):
    """只取轨迹里最后一个答案（不需要完整状态机时的轻量入口）。"""
    values = [a.payload for a in parse_trace(text) if a.kind == "ans"]
    return values[-1] if values else ""
