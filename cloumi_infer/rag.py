"""轻量检索器：把长资料裁剪成与问题最相关的若干句。

30M 级模型的瓶颈不是"读不到"，而是"读不准"：资料一长，关键句与问题之间的
距离超过局部窗口，信息只能靠压缩状态传递。把资料在送进模型前裁剪到最相关
的 1-3 句，等价于替模型完成了定位这一步。

纯 Python 实现，无第三方依赖：
    from nucleus.text.rag import select_context, build_rag_prompt
    ctx = select_context("香蕉多少钱一斤？", document, k=2)
    prompt = build_rag_prompt("香蕉多少钱一斤？", ctx)
"""
import re

_SPLIT = re.compile(r"[。！？；\n]+")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z]{2,}")


def split_sentences(text):
    """按中文标点切句，去掉空白与过短片段。"""
    parts = [s.strip() for s in _SPLIT.split(text or "")]
    return [s for s in parts if len(s) >= 4]


def _bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s}


def score(question, sentence):
    """问题与句子的相关性：字符 bigram/unigram 覆盖率 + 数字/英文词命中加权。

    覆盖率用问题侧归一化，避免长句天然占优。unigram 用于兜住"满 3 年"这类
    与问题只有单字重合、但实际是同一条件的句子。
    """
    qb = _bigrams(question)
    if not qb:
        return 0.0
    sb = _bigrams(sentence)
    qs = set(re.sub(r"\s+", "", question))
    ss = set(sentence)
    base = 0.6 * (len(qb & sb) / len(qb)) + 0.4 * (len(qs & ss) / max(len(qs), 1))
    bonus = 0.0
    for pat in (_NUM, _WORD):
        for tok in set(pat.findall(question)):
            if tok in sentence:
                bonus += 0.5
    return base + bonus


def select_context(question, document, k=2, max_chars=320):
    """从 document 里挑出与 question 最相关的 k 句（保持原文顺序）。

    返回句子列表；一句都匹配不上时返回原文前 k 句，保证不丢上下文。
    """
    sents = split_sentences(document)
    if not sents:
        return []
    # 资料本身不长时全部保留：裁剪会丢掉条件推理需要的上下文（如年假分档）
    if sum(len(s) for s in sents) <= max_chars:
        return sents
    ranked = sorted(range(len(sents)), key=lambda i: score(question, sents[i]), reverse=True)
    top = ranked[:k]
    if max(score(question, sents[i]) for i in top) <= 0:
        top = list(range(min(k, len(sents))))
    top.sort()
    out, used = [], 0
    for i in top:
        if used + len(sents[i]) > max_chars and out:
            break
        out.append(sents[i])
        used += len(sents[i])
    return out


def build_rag_prompt(question, sentences):
    """拼成与训练数据一致的输入格式（1. 2. 3. 编号）。"""
    body = "".join(f"{i}. {s}。\n" for i, s in enumerate(sentences, 1))
    return f"参考资料：\n{body}问题：{question}\n回答："
