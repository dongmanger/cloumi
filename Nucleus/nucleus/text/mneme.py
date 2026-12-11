"""Mneme：省算力的语义记忆层。

在 rag.py 的语义向量检索之上，补上记忆的三个语义维度：
- 关系（PersonModel）：每个对话对象的信任 / 依恋 / 重要度 / 分离代价；
- 情绪（emotion）：每条记忆的情绪残留，检索时增强；
- 来源（source）：remembered / reconstructed / inferred，抗幻觉。

与框架内其它记忆模块的关系（三层记忆，按算力由低到高）：
- memory.py：端侧轻量记忆，纯 Python 字符 n-gram，有「重要性×新近度×频率」衰减与淘汰；
- rag.py：主机语义检索，HelixLM 向量余弦，但无遗忘、无重要性、无来源；
- mneme.py（本模块）：把前两者的「衰减/重要性/淘汰」与「语义向量」合并，
  再补上关系 / 情绪 / 来源三个语义维度，形成「会遗忘、会记人、分得清记得还是脑补」的记忆。

设计原则（与"手调权重"路线相反）：
- 检索分数用「乘法组合」而非加权求和：各维度是合取关系，天然免调参；
  不出现 0.40/0.35 这类手调系数。
- 派生量（significance / loss_cost）用几何平均，保留"关系→依恋→重要→分离痛"
  的因果链结构，但参数不手调。
- importance / emotion 默认显式传入，并预留「模型判断」接口（省算力模型后续可用
  encode 顺带输出，不必改本模块）。

纯 Python、不依赖 torch，可独立运行（与 memory.py 一致）。语义向量由外部
embed_fn 提供（返回 list[float]），未提供时自动降级为字符 n-gram。
"""
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

# 来源标记：记得 / 重建 / 推断
SOURCE_REMEMBERED = "remembered"
SOURCE_RECONSTRUCTED = "reconstructed"
SOURCE_INFERRED = "inferred"


# ===================== 基础工具 =====================
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _lerp(current: float, target: float, rate: float) -> float:
    return current + _clamp(rate) * (target - current)


def _ngrams(text, n=2):
    t = "".join(str(text).split())
    if len(t) <= n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _jaccard(a, b, n=2):
    A = _ngrams(a, n)
    B = _ngrams(b, n)
    if not A or not B:
        return 0.0
    inter = len(A & B)
    return inter / (len(A) + len(B) - inter)


def _cosine(a, b):
    """list[float] 的余弦相似度（纯 Python）。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _geomean(vals: Sequence[float]) -> float:
    """几何平均（合取逻辑：任一维度为 0 则整体为 0），免调参的派生量实现。"""
    vals = [max(float(v), 0.0) for v in vals]
    if not vals or any(v <= 0.0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


# ===================== 记忆项 =====================
@dataclass
class MemoryItem:
    """一条语义记忆。vec 为可选语义向量（list[float]），无则降级字符 n-gram。"""

    text: str
    vec: Optional[List[float]] = None
    importance: float = 1.0      # 意义强度（小凌的 S），1.0=正常，>1 更重要
    emotion: float = 0.0         # 情绪残留（小凌的 E），[0,1]，检索时 (1+emotion) 增强
    source: str = SOURCE_REMEMBERED  # 来源标记：remembered / reconstructed / inferred
    relations: Tuple[str, ...] = ()  # 关联的关系对象（person_id 等）
    created: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    hits: int = 0                # 回忆强化次数（小凌的 Recall）


# ===================== 人物模型（关系状态） =====================
@dataclass
class PersonModel:
    """与某个对象的关系状态。派生量不存字段，用几何平均实时计算。"""

    person_id: str
    familiarity: float = 0.0       # 熟悉度
    trust: float = 0.0             # 信任
    attachment: float = 0.0        # 依恋
    expected_presence: float = 0.0  # 持续出现预期
    boundary_comfort: float = 0.5   # 边界舒适度

    @property
    def significance(self) -> float:
        """重要度（派生量）：熟悉 × 信任 × 依恋 × 期待的几何平均。

        合取逻辑：完全陌生、或完全不信任的人，即使期待他出现，也谈不上重要。
        """
        return _geomean([self.familiarity, self.trust,
                         self.attachment, self.expected_presence])

    @property
    def loss_cost(self) -> float:
        """分离代价（派生量）：依恋 × 重要度 × 期待的几何平均。

        "爱有多深，失去就有多痛"——用失去的痛苦反过来度量依恋强度。
        """
        return _geomean([self.attachment, self.significance, self.expected_presence])

    def update(self, rate: float = 0.3, **kw) -> "PersonModel":
        """lerp 平滑更新状态（rate 为平滑速率，非组合权重）。"""
        for k, v in kw.items():
            if hasattr(self, k) and not callable(getattr(self, k)):
                cur = float(getattr(self, k))
                setattr(self, k, _clamp(_lerp(cur, float(v), rate)))
        return self


# ===================== 语义记忆库 =====================
class MnemeStore:
    """语义记忆库：写入 / 检索 / 淘汰 + 关系状态。

    embed_fn(text) -> list[float]：可选的语义编码器（主机端传 HelixLM.encode 包装，
    端侧可不传，自动降级字符 n-gram）。
    """

    def __init__(self, embed_fn: Optional[Callable[[str], List[float]]] = None,
                 path: Optional[str] = None, capacity: int = 256, decay: float = 0.999):
        self.embed_fn = embed_fn
        self.path = path
        self.capacity = capacity
        self.decay = decay            # 每小时新近度衰减因子
        self.items: List[MemoryItem] = []
        self.persons: dict = {}
        self._load()

    # ---------- 持久化 ----------
    def _load(self):
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    raw = json.load(f)
                self.items = [MemoryItem(**it) for it in raw.get("items", [])]
                self.persons = {k: PersonModel(**v)
                                for k, v in raw.get("persons", {}).items()}
            except (json.JSONDecodeError, OSError, TypeError):
                self.items, self.persons = [], {}

    def save(self):
        if not self.path:
            return
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        raw = {
            "items": [{"text": it.text, "vec": it.vec, "importance": it.importance,
                       "emotion": it.emotion, "source": it.source,
                       "relations": list(it.relations), "created": it.created,
                       "last_access": it.last_access, "hits": it.hits}
                      for it in self.items],
            "persons": {k: {"person_id": p.person_id, "familiarity": p.familiarity,
                            "trust": p.trust, "attachment": p.attachment,
                            "expected_presence": p.expected_presence,
                            "boundary_comfort": p.boundary_comfort}
                        for k, p in self.persons.items()},
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)

    # ---------- 写入 ----------
    def add(self, text: str, *, vec: Optional[List[float]] = None,
            importance: float = 1.0, emotion: float = 0.0,
            source: str = SOURCE_REMEMBERED, relations: Iterable[str] = ()) -> MemoryItem:
        if vec is None and self.embed_fn is not None:
            vec = self.embed_fn(str(text))
        item = MemoryItem(text=str(text), vec=vec,
                          importance=float(importance), emotion=_clamp(emotion),
                          source=source, relations=tuple(relations))
        self.items.append(item)
        self._evict()
        return item

    # ---------- 检索 ----------
    def _similarity(self, item: MemoryItem, qvec, qtext: str) -> float:
        if qvec is not None and item.vec is not None:
            # 余弦映射到 [0,1]（原值 ∈[-1,1]）
            return (_cosine(qvec, item.vec) + 1.0) / 2.0
        return _jaccard(item.text, qtext)

    def _score(self, item: MemoryItem, qvec, qtext: str, now: float) -> float:
        sim = self._similarity(item, qvec, qtext)
        age_h = max((now - item.last_access) / 3600.0, 0.0)
        recency = self.decay ** age_h
        # 乘法组合（合取）：相似度 × 意义 × 新近度 × (1+情绪)
        return sim * item.importance * recency * (1.0 + item.emotion)

    def query(self, text: str, *, top_k: int = 4, min_score: float = 0.0,
              relations: Optional[Iterable[str]] = None, touch: bool = True):
        """检索最相关记忆，返回 [(score, MemoryItem), ...]。

        touch=True（默认）：更新访问状态（last_access / hits，回忆即强化）。
        touch=False：仅检索、不强化，供 Hippocampus 做「采纳才强化」的闭环。
        """
        qvec = self.embed_fn(str(text)) if self.embed_fn is not None else None
        now = time.time()
        want_rel = set(relations) if relations is not None else None
        scored = []
        for it in self.items:
            if want_rel is not None and not want_rel.intersection(it.relations):
                continue
            s = self._score(it, qvec, str(text), now)
            if s < min_score:
                continue
            scored.append((s, it))
        scored.sort(key=lambda x: -x[0])
        out = []
        for s, it in scored[:top_k]:
            if touch:
                it.last_access = now
                it.hits += 1
            out.append((s, it))
        return out

    # ---------- 淘汰 ----------
    def _evict(self):
        if len(self.items) <= self.capacity:
            return
        now = time.time()
        self.items.sort(key=lambda it: self._score(it, None, it.text, now))
        self.items = self.items[len(self.items) - self.capacity:]

    # ---------- 关系 ----------
    def person(self, person_id: str) -> PersonModel:
        return self.persons.setdefault(person_id, PersonModel(person_id=person_id))

    def update_person(self, person_id: str, rate: float = 0.3, **kw) -> PersonModel:
        return self.person(person_id).update(rate=rate, **kw)


# ===================== 自检 =====================
if __name__ == "__main__":
    import tempfile

    store = MnemeStore(capacity=3, decay=1.0)  # decay=1 关闭时间衰减，便于自检
    store.add("我喜欢蓝色", importance=1.0, emotion=0.0)
    store.add("我叫小明", importance=2.0, emotion=0.0)
    store.add("我的狗叫旺财", importance=1.0, emotion=0.8)

    print("检索'你喜欢什么颜色':",
          [(round(s, 3), it.text) for s, it in store.query("你喜欢什么颜色")])

    # 关系派生量
    p = store.update_person("alice", trust=0.8, familiarity=0.6,
                            attachment=0.7, expected_presence=0.5)
    print(f"alice 重要度={p.significance:.3f} 分离代价={p.loss_cost:.3f}")

    # 淘汰：再加一条触发淘汰（importance 最低的旧记忆被移除）
    store.add("我在北京工作", importance=3.0)
    print("淘汰后:", [it.text for it in store.items])
