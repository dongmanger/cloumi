"""RAG 前置处理：检索上下文、拼接 prompt、事实校验。

纯 Python，无第三方依赖。服务端按需启用（--knowledge 指定知识库目录）。
"""

from __future__ import annotations

import re
from typing import Optional

from ..kb import KnowledgeBase, build_context
from ..rag import build_rag_prompt, select_context

# 资料里出现的数字 token（支持千分位与小数）
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def extract_prompt(body: dict) -> str:
    """只取最后一条用户消息。

    训练数据是单轮「问题 -> 回答」，没有多轮分隔格式。把历史消息拼成一段
    纯文本会让模型看到分布外输入，表现为续写碎片而不是回答。
    """
    messages = body.get("messages") or []
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content
                              if isinstance(c, dict))
        if content and content.strip():
            return content.strip()
    return ""


def _numbers(text: str) -> set:
    """抽取事实数字，只比较至少两位的数字（单个数字常是序号）。"""
    return {t.replace(",", "") for t in _NUM.findall(text or "")
            if len(t.replace(",", "").replace(".", "")) >= 2}


def ground_answer(answer: str, sentences: list) -> str:
    """RAG 场景的事实校验：答不准就回退到资料原句。

    小模型能读进资料但复述精确数字时会丢位，这类错误比不回答更伤信任。
    抽取式回退在事实型问答上比生成式可靠。
    """
    if not sentences:
        return answer
    body = "；".join(sentences)
    ans = (answer or "").strip()
    if len(ans) < 6 or "资料中未提及" in ans:
        return f"根据资料，{body}。"
    src = _numbers(body)
    ans_nums = _numbers(ans)
    # 资料里的数字必须全部复述，且回答不能出现资料外的数字
    if src and (src - ans_nums or ans_nums - src):
        return f"根据资料，{body}。"
    # 回答与资料几乎没有字符重合，说明模型没在读资料
    if len(set(ans) & set(body)) / max(len(set(body)), 1) < 0.3:
        return f"根据资料，{body}。"
    # 长资料模型会漏项或编造，回答明显短于资料时直接回退
    if len(body) > 60 and len(ans) < len(body) * 0.6:
        return f"根据资料，{body}。"
    return ans


class RagFlow:
    """请求级 RAG：用户自带 documents 优先，否则查本地知识库。"""

    def __init__(self, kb_path: Optional[str] = None,
                 threshold: float = 0.7):
        self.kb = KnowledgeBase.load(kb_path) if kb_path else None
        self.threshold = threshold

    def prepare(self, question: str, body: dict) -> tuple[str, list]:
        """返回 (最终 prompt, 命中的资料句)；无命中时 sentences 为空。"""
        sentences: list = []
        docs = body.get("documents")
        want_rag = bool(body.get("rag"))
        if isinstance(docs, list) and docs:
            text = "\n".join(str(d) for d in docs)[:6000]
            sentences = select_context(question, text, k=2)
        elif self.kb is not None and len(self.kb):
            # 5 字以下短查询（寒暄）不检索：bigram 太少，会匹配到任意文档
            if len(re.sub(r"\s", "", question)) >= 5:
                hits = self.kb.search(question, k=3)
                if hits and (want_rag or hits[0][1] >= self.threshold):
                    sentences = build_context(question, hits)
        if sentences:
            return build_rag_prompt(question, sentences), sentences
        return question, []
