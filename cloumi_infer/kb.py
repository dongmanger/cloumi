"""轻量知识库：倒排索引 + 两阶段检索，纯 Python 无第三方依赖。

设计取舍：
- 只对 title 建 bigram 倒排索引。48K 条条目时索引约 70 万 posting，启动 1 秒内
  可建完、内存可控；对全文建索引会膨胀到几 GB，得不偿失。
- 命中候选后再用 rag.select_context 从 content 里挑相关句，等价于两阶段检索：
  粗排靠 title，精排靠句子。
- 打分是 idf 加权的 bigram 覆盖率，与 rag.score 同源，避免两套相关性口径。
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

from .rag import select_context

_SPLIT = re.compile(r"[。！？；\n]+")


def _grams(text):
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _chars(text):
    return set(re.sub(r"\s+", "", text or ""))


def _norm(text):
    return re.sub(r"[\s，。？！?、,.!;；:：\"'“”‘’()（）]+", "", text or "")


def _split_sentences(text):
    parts = [s.strip() for s in _SPLIT.split(text or "")]
    return [s for s in parts if len(s) >= 4]


class KnowledgeBase:
    def __init__(self, docs):
        self.docs = docs
        self._post = defaultdict(list)     # bigram -> doc ids
        self._post1 = defaultdict(list)    # 单字 -> doc ids
        self._charsets = []                # 每条 title 的字符集合，用于稀有字惩罚
        self._titles = []
        for i, d in enumerate(docs):
            title = d.get("title", "")
            self._titles.append(_norm(title))
            chars = _chars(title)
            self._charsets.append(chars)
            for g in _grams(title):
                self._post[g].append(i)
            for c in chars:
                self._post1[c].append(i)
        self._n = max(len(docs), 1)

    def _idf(self, df):
        return math.log(1.0 + self._n / max(df, 1))

    @classmethod
    def load(cls, root):
        """加载目录下所有 .jsonl / .md / .txt 作为知识条目。

        .jsonl 每行 {"title": ..., "content": ...}；.md/.txt 整个文件作为一条，
        title 取首个非空行。
        """
        docs = []
        if not root or not os.path.isdir(root):
            return cls(docs)
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                continue
            lower = name.lower()
            try:
                if lower.endswith(".jsonl"):
                    with open(path, encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            o = json.loads(line)
                            title = (o.get("title") or o.get("question") or "").strip()
                            content = (o.get("content") or o.get("answer") or "").strip()
                            if title and content:
                                docs.append({"title": title, "content": content,
                                             "source": o.get("source", name)})
                elif lower.endswith((".md", ".txt")):
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        text = f.read().strip()
                    if text:
                        title = next((ln.strip() for ln in text.splitlines() if ln.strip()), name)
                        docs.append({"title": title, "content": text, "source": name})
            except (OSError, ValueError):
                continue
        return cls(docs)

    def __len__(self):
        return len(self.docs)

    def search(self, query, k=3):
        """返回 [(doc, score)]，score 为 idf 加权的字符/双字覆盖率，0~1 附近。

        只用 bigram 会漏掉单字实词：「铁的原子序数」和「金原子的原子序数」
        bigram 几乎全重合，铁/金的差别恰恰只在单字上。因此加一路单字索引，
        按 idf 加权后与 bigram 分数融合——「的」「是」这类高频字权重自动趋近于 0。
        """
        q_bi = _grams(query)
        q_uni = _chars(query)
        if not q_bi and not q_uni:
            return []
        bi, uni = Counter(), Counter()
        for g in q_bi:
            ids = self._post.get(g)
            if not ids:
                continue
            idf = self._idf(len(ids))
            for i in ids:
                bi[i] += idf
        for c in q_uni:
            ids = self._post1.get(c)
            if not ids:
                continue
            idf = self._idf(len(ids))
            for i in ids:
                uni[i] += idf
        if not bi and not uni:
            return []
        # 候选只保留两路各自的前 200，避免常见字把全集都拉进来
        cand = {i for i, _ in bi.most_common(200)} | {i for i, _ in uni.most_common(200)}
        db = sum(self._idf(len(self._post.get(g, ()))) for g in q_bi) or 1.0
        du = sum(self._idf(len(self._post1.get(c, ()))) for c in q_uni) or 1.0
        qn = _norm(query)
        # 查询里 idf 最高的几个单字是区分性最强的（「铁」vs「金」），若标题完全
        # 没有这些字，说明命中的只是「原子序数是多少」这类问法外壳，必须扣分。
        rare = sorted(q_uni, key=lambda c: -self._idf(len(self._post1.get(c, ()))))[:3]
        scored = []
        for i in cand:
            s = 0.65 * (bi.get(i, 0.0) / db) + 0.35 * (uni.get(i, 0.0) / du)
            t = self._titles[i]
            # 整句包含（问句与标题互为子串）说明问法几乎一致，直接给加成
            if t and len(t) >= 4 and (qn in t or t in qn):
                s += 0.2
            ts = self._charsets[i]
            s -= 0.1 * sum(1 for c in rare if c not in ts)
            scored.append((s, i))
        scored.sort(reverse=True)
        return [(self.docs[i], s) for s, i in scored[:k]]


def build_context(question, hits, max_sentences=1, max_chars=220):
    """把检索命中整理成给模型看的相关句列表（去重、保持原文顺序、限长）。

    资料必须短。30M 级模型在 4 句以上的资料里抓不住关键数字，实测「水的沸点」
    喂 4 句时只答出「沸点会受到影响」，喂 1 句时能准确答出 100 摄氏度。
    同理，第二名命中如果只是共享了「多长」「怎么」这类问法词，混进来会把数字
    带跑（「长城有多长」混入马拉松后，模型答成 28.195 英里），所以只保留与
    第一名同档的命中。
    """
    if not hits:
        return []
    top_score = hits[0][1]
    used = [hits[0]]
    for doc, s in hits[1:]:
        if s >= top_score * 0.9:
            used.append((doc, s))
    sentences = []
    seen = set()
    for doc, score in used:
        picked = select_context(question, doc["content"], k=1, max_chars=max_chars)
        if not picked:
            picked = _split_sentences(doc["content"])[:1]
        for s in picked:
            if s in seen:
                continue
            seen.add(s)
            sentences.append(s)
    total, out = 0, []
    for s in sentences:
        if len(out) >= max_sentences:
            break
        if total + len(s) > max_chars and out:
            break
        out.append(s)
        total += len(s)
    return out
