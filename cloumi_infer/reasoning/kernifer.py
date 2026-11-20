# -*- coding: utf-8 -*-
"""Kernifer：可编辑推理图 + 多线程对抗的协议层（纯 Python，无 torch 依赖）。

移植自 `g:\\Cloumi\\Kernifer\\kernifer.py`，作为 CloumiInfer 的思维链运行时。
Kernifer 不是新的 CoT 文本格式，而是一个**状态机**：把「思考」建模成对
两个可变槽（过程图、答案槽）的动作序列，并允许回溯与并行线程。

动作：
    ① 提问 / 分步：question / step 节点挂到依赖图上（带节点级置信度 conf）
    ② 回溯 back(to_id)：作废该节点的下游，保留废稿供审计
    ③ 提交 commit_answer：答案槽可被整体替换（带单调性约束）
    ④ 反驳 refute：另一线程指出某步错误 -> 该步 stale 并沿依赖传播

模仿高智商人类的四个补充动作：
    ⑤ commit / chunk：把已验证的步骤「固化」成前提，多步压成一个块。
    ⑥ verify via=...：换一条**独立路径**校验节点（逆运算代回 / 边界值 / 特例）。
    ⑦ switch：卡住时换表征，而不是原路重写（旧路径 suppress，留档但禁止引用）。
    ⑧ suppress / meta：主动抑制某条思路，或对方法本身下判断（整体重启）。

不变量：
    1. 节点四态：active / retracted / stale / suppressed
    2. 回溯只作废「该节点的下游」，无关分支不受影响
    3. 答案替换必须单调：verified 直接换；否则置信度需超过旧值 + delta
    4. 依赖失效跨线程传播
    5. 已 commit 的节点不可直接反驳，需先解除固化

设计文档：`g:\\Cloumi\\Kernifer\\DESIGN.md`
"""
from collections import defaultdict
from dataclasses import dataclass, field

ACTIVE, RETRACTED, STALE, SUPPRESSED = "active", "retracted", "stale", "suppressed"


@dataclass
class Node:
    """推理图节点：一个问题或一个推导步骤。"""

    id: int
    kind: str                     # "question" | "step" | "chunk"
    parent: int                   # 依赖的父节点 id；0 = 从题目出发
    text: str
    thread: str
    status: str = ACTIVE
    version: int = 1
    conf: float = 1.0             # 节点级置信度：低置信触发 verify / switch
    committed: bool = False       # 已固化：作为前提，不再逐条回看
    span: tuple = None            # chunk 节点覆盖的 (from_id, to_id)

    def to_dict(self):
        return dict(id=self.id, kind=self.kind, parent=self.parent,
                    text=self.text, thread=self.thread,
                    status=self.status, version=self.version,
                    conf=self.conf, committed=self.committed,
                    span=list(self.span) if self.span else None)


@dataclass
class Answer:
    """答案槽的一个版本。source 指向支撑它的最后一步。"""

    value: str
    version: int
    confidence: float
    source: int
    verified: bool = False
    stale: bool = False

    def to_dict(self):
        return dict(value=self.value, version=self.version,
                    confidence=self.confidence, source=self.source,
                    verified=self.verified, stale=self.stale)


@dataclass
class Thread:
    """一条思考线程。can_read 是可见性白名单（默认谁都不给读）。"""

    name: str
    role: str                     # "prover" | "refuter" | "explore"
    hypothesis: str = ""
    can_read: set = field(default_factory=set)


class Kernifer:
    """单实例 = 一次求解会话，持有若干线程与共享答案槽。"""

    def __init__(self, answer_delta=0.1):
        self.answer_delta = answer_delta
        self.nodes = {}
        self._next_id = 1
        self.children = defaultdict(set)     # parent_id -> {child_id}
        self.threads = {}
        self.answers = {}                    # thread -> 当前 Answer
        self.answer_history = []             # 被替换掉的旧答案（审计用）
        self.events = []                     # 动作日志，可直接转训练目标

    # ---------- 线程 ----------
    def add_thread(self, name, role="prover", hypothesis="", can_read=()):
        """新建线程。对抗型里 refuter 需要 can_read 指向 prover。"""
        self.threads[name] = Thread(name=name, role=role,
                                    hypothesis=hypothesis,
                                    can_read=set(can_read))
        self.events.append(("thread", name, role))
        return name

    def _check_thread(self, name):
        if name not in self.threads:
            raise KeyError(f"未知线程：{name}")

    def can_see(self, reader, writer):
        """可见性：自己永远可见；其余看白名单。"""
        if reader == writer:
            return True
        return writer in self.threads[reader].can_read

    # ---------- 动作 ①：提问 / 分步 ----------
    def add_node(self, thread, text, kind="step", parent=0, conf=1.0):
        """挂一个节点。parent 必须属于本线程，且处于 active。"""
        self._check_thread(thread)
        if parent:
            p = self.nodes.get(parent)
            if p is None:
                raise KeyError(f"父节点不存在：{parent}")
            if p.thread != thread:
                raise ValueError("父节点必须属于同一线程（跨线程结论走 refute/共享答案）")
            if p.status != ACTIVE:
                raise ValueError(f"父节点 {parent} 状态为 {p.status}，不能在其上继续推导")
        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = Node(id=nid, kind=kind, parent=parent,
                               text=text, thread=thread, conf=conf)
        self.children[parent].add(nid)
        self.events.append((kind, thread, nid, parent, text, conf))
        return nid

    def question(self, thread, text, parent=0):
        return self.add_node(thread, text, kind="question", parent=parent)

    def step(self, thread, text, parent=0, conf=1.0):
        return self.add_node(thread, text, kind="step", parent=parent, conf=conf)

    # ---------- 动作 ②：回溯 ----------
    def back(self, thread, to_id):
        """作废 to_id 之后该线程的全部 active 节点（保留为废稿）。

        返回 (被作废节点集合, 因依赖失效而 stale 的节点集合)。
        注意：to_id 本身保留，语义是「从这一步重新往下走」。
        """
        self._check_thread(thread)
        if to_id not in self.nodes:
            raise KeyError(f"回溯目标不存在：{to_id}")
        dropped = {n.id for n in self.nodes.values()
                   if n.thread == thread and n.id > to_id and n.status == ACTIVE}
        for nid in dropped:
            self.nodes[nid].status = RETRACTED
            self.nodes[nid].committed = False   # 被回退的固化前提自动失效
        stale = self._propagate(dropped)
        self.events.append(("back", thread, to_id, sorted(dropped)))
        return dropped, stale

    def _propagate(self, roots):
        """从被作废的节点出发，沿依赖边把下游标 stale（跨线程）。"""
        stale = set()
        frontier = list(roots)
        while frontier:
            cur = frontier.pop()
            for child in self.children.get(cur, ()):
                node = self.nodes[child]
                if node.status == ACTIVE:
                    node.status = STALE
                    stale.add(child)
                    frontier.append(child)
                elif node.status == STALE and child not in stale:
                    frontier.append(child)
        return stale

    # ---------- 动作 ③：提交答案 ----------
    def commit_answer(self, thread, value, source=0, confidence=0.5,
                      verified=False):
        """替换答案槽。返回 True=接受，False=被单调性约束拒绝。"""
        self._check_thread(thread)
        old = self.answers.get(thread)
        if old is not None:
            better = (verified and not old.verified) or (
                confidence > old.confidence + self.answer_delta)
            if not better:
                self.events.append(("reject_answer", thread, value,
                                    round(confidence, 3)))
                return False
            old_copy = Answer(**old.to_dict())
            old_copy.stale = True
            self.answer_history.append(old_copy)
        version = 1 if old is None else old.version + 1
        self.answers[thread] = Answer(value=value, version=version,
                                      confidence=confidence, source=source,
                                      verified=verified)
        self.events.append(("answer", thread, value, version))
        return True

    # ---------- 动作 ④：反驳 ----------
    def refute(self, refuter, target_node, reason=""):
        """对抗线程指出某个节点错误：标记 stale 并向下游传播。"""
        self._check_thread(refuter)
        node = self.nodes.get(target_node)
        if node is None:
            raise KeyError(f"目标节点不存在：{target_node}")
        if not self.can_see(refuter, node.thread):
            raise PermissionError(f"线程 {refuter} 无权读取 {node.thread} 的节点")
        if node.status != ACTIVE:
            return 0
        if node.committed:
            # 已固化的前提要推翻，必须先显式解除固化（留下审计痕迹）
            node.committed = False
            self.events.append(("uncommit", node.thread, target_node))
        node.status = STALE
        stale = self._propagate({target_node})
        self.events.append(("refute", refuter, target_node, reason))
        return 1 + len(stale)

    # ---------- 动作 ⑤：固化 / 分块 ----------
    def commit(self, thread, node_id):
        """把节点固化成前提：之后不再逐条回看，反驳需先解除固化。"""
        self._check_thread(thread)
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(f"节点不存在：{node_id}")
        if node.status != ACTIVE:
            raise ValueError(f"只能固化 active 节点，当前 {node.status}")
        node.committed = True
        self.events.append(("commit", thread, node_id))
        return node_id

    def chunk(self, thread, from_id, to_id, text=""):
        """把 [from_id, to_id] 这段已固化步骤压成一个块，父节点指向块。"""
        self._check_thread(thread)
        span = [nid for nid in sorted(self.nodes)
                if from_id <= nid <= to_id
                and self.nodes[nid].thread == thread
                and self.nodes[nid].status == ACTIVE]
        if not span:
            raise ValueError("区间内没有可打包的 active 节点")
        for nid in span:
            self.nodes[nid].committed = True
        parent = self.nodes[from_id].parent
        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = Node(id=nid, kind="chunk", parent=parent, text=text,
                               thread=thread, committed=True,
                               span=(from_id, to_id))
        self.children[parent].add(nid)
        self.events.append(("chunk", thread, nid, parent, from_id, to_id, text))
        return nid

    # ---------- 动作 ⑥：独立路径校验 ----------
    def verify(self, thread, node_id, via="inverse", ok=True, actual=None):
        """用另一条独立路径复核节点。ok=False 时节点失效并传播。"""
        self._check_thread(thread)
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(f"节点不存在：{node_id}")
        if node.status != ACTIVE:
            return 0
        if not ok:
            if node.committed:
                node.committed = False
                self.events.append(("uncommit", node.thread, node_id))
            node.status = STALE
            stale = self._propagate({node_id})
            self.events.append(("verify", thread, node_id, via, None, actual))
            return 1 + len(stale)
        self.events.append(("verify", thread, node_id, via, ok, actual))
        return 0

    # ---------- 动作 ⑦：换表征 ----------
    def switch(self, thread, to, reason="stuck"):
        """卡住时换表征：旧路径标记 suppressed（留档但禁止引用）。"""
        self._check_thread(thread)
        dropped = [n.id for n in self.nodes.values()
                   if n.thread == thread and n.status == ACTIVE
                   and not n.committed]
        for nid in dropped:
            self.nodes[nid].status = SUPPRESSED
        self.events.append(("switch", thread, to, reason, sorted(dropped)))
        return dropped

    # ---------- 动作 ⑧：抑制 / 元层判断 ----------
    def suppress(self, thread, node_id):
        """压制某条思路：留档、不参与后续引用，防止上下文锚定。"""
        self._check_thread(thread)
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(f"节点不存在：{node_id}")
        node.status = SUPPRESSED
        node.committed = False
        self.events.append(("suppress", thread, node_id))
        return node_id

    def meta(self, thread, verdict):
        """对方法本身下判断。verdict=plan-wrong 时整体重启（未固化步骤作废）。"""
        self._check_thread(thread)
        killed = []
        if verdict == "plan-wrong":
            # 题目节点不属于「方法」，整体重启只作废未固化的推导步骤
            killed = [n.id for n in self.nodes.values()
                      if n.thread == thread and n.status == ACTIVE
                      and not n.committed and n.kind == "step"]
            for nid in killed:
                self.nodes[nid].status = RETRACTED
        self.events.append(("meta", thread, verdict, sorted(killed)))
        return killed

    # ---------- 查询 ----------
    def active_path(self, thread):
        """该线程当前有效的节点（按 id 升序）。"""
        self._check_thread(thread)
        return [self.nodes[i] for i in sorted(self.nodes)
                if self.nodes[i].thread == thread
                and self.nodes[i].status == ACTIVE]

    def archive(self, thread):
        """废稿：被回溯丢弃的节点，供后续分析。"""
        self._check_thread(thread)
        return [self.nodes[i] for i in sorted(self.nodes)
                if self.nodes[i].thread == thread
                and self.nodes[i].status == RETRACTED]

    def snapshot(self):
        """可序列化快照（替代「整个 cache 深拷贝」的轻量状态）。"""
        return {
            "nodes": [n.to_dict() for n in sorted(self.nodes.values(),
                                                  key=lambda x: x.id)],
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
            "history": [a.to_dict() for a in self.answer_history],
            "events": self.events,
        }

    def to_target(self):
        """转成训练目标文本（控制标记协议，见 Kernifer/DESIGN.md）。"""
        out = []
        for ev in self.events:
            if ev[0] == "thread":
                out.append(f"<|thread {ev[1]} role={ev[2]}|>")
            elif ev[0] in ("question", "step"):
                conf = ev[5] if len(ev) > 5 else 1.0
                c = f" conf={conf:.2f}" if conf < 0.95 else ""
                out.append(f"<{ev[0]} id={ev[2]} parent={ev[3]}{c}> {ev[4]}")
            elif ev[0] == "back":
                out.append(f"<|back to={ev[2]}|>")
            elif ev[0] == "answer":
                out.append(f"<|ans v={ev[3]}|> {ev[2]}")
            elif ev[0] == "refute":
                out.append(f"<|refute node={ev[2]}|> {ev[3]}")
            elif ev[0] == "commit":
                out.append(f"<|commit node={ev[2]}|>")
            elif ev[0] == "uncommit":
                out.append(f"<|uncommit node={ev[2]}|>")
            elif ev[0] == "chunk":
                out.append(f"<chunk id={ev[2]} from={ev[4]} to={ev[5]}> {ev[6]}")
            elif ev[0] == "verify":
                res = "ok" if ev[4] else f"fail 应为 {ev[5]}"
                out.append(f"<|verify node={ev[2]} via={ev[3]}|> {res}")
            elif ev[0] == "switch":
                out.append(f"<|switch to={ev[2]} reason={ev[3]}|>")
            elif ev[0] == "suppress":
                out.append(f"<|suppress node={ev[2]}|>")
            elif ev[0] == "meta":
                out.append(f"<|meta verdict={ev[2]}|>")
        return "\n".join(out)
