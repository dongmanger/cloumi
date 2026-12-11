"""Memory 模块：本地持久化记忆库（写入 / 检索 / 淘汰）。

对应"笔记本 + 复习 + 固化 + 淘汰"的端侧记忆机制：
- 写入（add）：记录一条记忆，持久化到本地 JSON；
- 检索（query）：用轻量字符 n-gram 相似度，按需召回最相关记忆；
- 淘汰（evict）：综合"重要性 × 新近度 × 使用频率"打分，超容量时淘汰最低分。

设计约束：
- 纯 Python（不依赖 torch/numpy），端侧（ESP32 等）可独立运行；
- 检索不依赖外部 embedding 模型，保持自研、轻量。
"""
import json
import os
import time


def _ngrams(text, n=2):
    """字符级 n-gram，中文友好（无需分词）。"""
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


class MemoryStore:
    """本地记忆库。每条记忆 = {text, key, importance, created, last_access, hits}。"""

    def __init__(self, path="memory.json", capacity=256, decay=0.999):
        self.path = path
        self.capacity = capacity
        self.decay = decay  # 每小时衰减因子（新近度）
        self.items = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    self.items = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.items = []

    def save(self):
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=2)

    def add(self, text, key="", importance=1.0):
        """写入一条记忆。"""
        now = time.time()
        self.items.append({
            "text": str(text),
            "key": str(key),
            "importance": float(importance),
            "created": now,
            "last_access": now,
            "hits": 0,
        })
        self._evict()

    def _score(self, it, now):
        """综合分 = 重要性 × 新近度（时间衰减）× 使用频率。"""
        age_h = max((now - it.get("last_access", now)) / 3600.0, 0.0)
        recency = self.decay ** age_h
        return it.get("importance", 1.0) * recency * (1.0 + it.get("hits", 0))

    def _evict(self):
        """超容量时，淘汰综合分最低的记忆（保留高分）。"""
        if len(self.items) <= self.capacity:
            return
        now = time.time()
        self.items.sort(key=lambda it: self._score(it, now))
        self.items = self.items[len(self.items) - self.capacity:]

    def query(self, text, top_k=4, min_score=0.0):
        """检索最相关的记忆，并更新其访问时间/次数。"""
        now = time.time()
        scored = []
        for it in self.items:
            sim = _jaccard(it["text"], text)
            if sim < min_score:
                continue
            scored.append((sim, it))
        scored.sort(key=lambda x: -x[0])
        out = []
        for sim, it in scored[:top_k]:
            it["last_access"] = now
            it["hits"] = it.get("hits", 0) + 1
            out.append(it["text"])
        return out


def augment(text, store, top_k=4, min_score=0.1, prefix="已知"):
    """把检索到的记忆拼进上下文前缀，供生成时参考（端侧 RAG 最小实现）。

    返回 (增强后的文本, 命中的记忆列表)。生成时用增强后的文本作为输入，
    即可让模型"看见"与当前问题相关的历史记忆。
    """
    mems = store.query(text, top_k=top_k, min_score=min_score)
    if not mems:
        return text, []
    ctx = prefix + "：" + "；".join(mems)
    return ctx + " " + text, mems


if __name__ == "__main__":
    # 自检：写入 / 检索 / 淘汰
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "nucleus_memory_test.json")
    store = MemoryStore(path=path, capacity=3)
    store.add("我喜欢蓝色", importance=1.0)
    store.add("我叫小明", importance=1.5)
    store.add("我的狗叫旺财", importance=1.0)
    print("写入后:", [it["text"] for it in store.items])
    print("检索'你喜欢什么颜色':", store.query("你喜欢什么颜色"))
    # 容量 3，再加一条触发淘汰（importance=2.0 最高，应淘汰最低分的旧记忆）
    store.add("我在北京工作", importance=2.0)
    print("淘汰后:", [it["text"] for it in store.items])
    print("增强prompt:", augment("你喜欢什么颜色", store)[0])
    if os.path.exists(path):
        os.remove(path)
