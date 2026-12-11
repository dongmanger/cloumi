"""RAG：外置知识库 + 向量语义检索 + 网络搜索 + 编排生成。

单一主干（HelixLM）只负责「理解 + 组织」，事实性知识外置：
- 本地知识库：文档分块 → 主干 encode 成向量 → 余弦检索
- 网络搜索：抽象接口，本地命中不足时兜底
- 编排器（RagAgent）：检索 → 拼 context → 主干增量生成

prompt 格式（训练与推理保持一致）：
参考知识：
1. {chunk1}
2. {chunk2}

问题：{query}
回答：
"""
import re
import urllib.parse
import urllib.request

from . import backend as B

PROMPT_HEAD = "参考知识：\n"
PROMPT_Q = "\n问题：{q}\n回答："


def build_prompt(chunks, query):
    """把检索到的知识块拼成 prompt（训练与推理共用同一格式）。

    chunks: 知识文本列表；query: 问题。返回完整 prompt（含「回答：」前缀）。
    """
    if not chunks:
        return "问题：{q}\n回答：".format(q=query)
    body = PROMPT_HEAD
    for i, c in enumerate(chunks, 1):
        body += f"{i}. {c}\n"
    return body + PROMPT_Q.format(q=query)


def split_chunks(text, size=96, overlap=0):
    """把长文本按字符切成小块（中文友好，按字符边界切）。"""
    text = str(text).strip()
    if not text:
        return []
    step = max(size - overlap, 1)
    chunks = []
    for i in range(0, len(text), step):
        c = text[i:i + size]
        if c.strip():
            chunks.append(c.strip())
    return chunks


class VectorStore:
    """向量知识库：文本块 + 向量，余弦相似度检索。"""

    def __init__(self):
        self.texts = []
        self.vecs = []   # 每个是 1-D tensor [dim]

    def __len__(self):
        return len(self.texts)

    def add(self, text, vec):
        self.texts.append(text)
        self.vecs.append(vec.detach())

    def add_many(self, texts, vecs):
        for t, v in zip(texts, vecs):
            self.add(t, v)

    def search(self, qvec, top_k=4):
        """返回 [(score, text), ...]，score 为余弦相似度（越大越相关）。"""
        if not self.vecs:
            return []
        V = B.torch.stack(self.vecs)                       # [N, dim]
        V = B.F.normalize(V, dim=-1)
        q = B.F.normalize(qvec.unsqueeze(0), dim=-1)       # [1, dim]
        sims = (V * q).sum(dim=-1)                          # [N]
        k = min(top_k, len(self.vecs))
        top = sims.topk(k)
        out = []
        for idx, s in zip(top.indices.tolist(), top.values.tolist()):
            out.append((s, self.texts[idx]))
        return out


class SearchBackend:
    """网络搜索抽象接口。返回 [(title_or_snippet, url_or_text), ...]。"""

    def search(self, query, top_k=4):
        raise NotImplementedError


class DuckDuckGoSearch(SearchBackend):
    """DuckDuckGo HTML 版搜索（无需 key，尽力而为，失败返回空列表）。"""

    def search(self, query, top_k=4):
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                page = r.read().decode("utf-8", "ignore")
        except Exception:
            return []
        snippets = re.findall(
            r'class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
        out = []
        for s in snippets:
            txt = re.sub(r"<[^>]+>", "", s).strip()
            txt = urllib.parse.unquote(txt)
            if txt and txt not in [x[0] for x in out]:
                out.append((txt, ""))
            if len(out) >= top_k:
                break
        return out


class RagAgent:
    """编排器：query → 本地知识库检索 → 不足则网络搜索 → 拼 context → 主干生成。"""

    def __init__(self, model, vocab, search=None, device=None,
                 local_top_k=4, min_local_score=0.0, max_gen=128):
        self.model = model
        self.vocab = vocab
        self.device = device if device is not None else next(model.parameters()).device
        self.kb = VectorStore()
        self.search = search
        self.local_top_k = local_top_k
        self.min_local_score = min_local_score
        self.max_gen = max_gen
        self.embed_dim = model.tok_emb.embedding_dim

    def _encode_text(self, text, max_seq=256):
        """text -> [embed] 语义向量（主干 encode，平均池化）。"""
        toks = [t for t in self.vocab.encode(text) if 0 < t < self.vocab.vocab_size]
        toks = toks[:max_seq]
        if not toks:
            return B.torch.zeros(self.embed_dim, device=self.device)
        x = B.torch.tensor([toks], dtype=B.torch.long, device=self.device)
        return self.model.encode(x, pool="mean")[0]

    def add_knowledge(self, text, chunk_size=96):
        """把一段知识分块、向量化后加入本地知识库。"""
        chunks = split_chunks(text, size=chunk_size)
        for c in chunks:
            self.kb.add(c, self._encode_text(c))

    def add_knowledge_many(self, texts, chunk_size=96):
        for t in texts:
            self.add_knowledge(t, chunk_size=chunk_size)

    def retrieve(self, query):
        """检索本地知识库；不足则走网络搜索。返回 [(score, text), ...]。"""
        qvec = self._encode_text(query)
        hits = self.kb.search(qvec, top_k=self.local_top_k)
        # 本地命中不足（无结果或最高分低于阈值）时，网络搜索兜底
        if (not hits or hits[0][0] < self.min_local_score) and self.search is not None:
            for snip, _ in self.search.search(query, top_k=4):
                hits.append((0.0, snip))
        return hits

    @B.torch.no_grad()
    def respond(self, query, max_gen=None, temperature=0.6, rep_penalty=1.2):
        """检索 + 生成。返回 (命中块列表, 回答文本)。"""
        self.model.eval()
        hits = self.retrieve(query)
        chunks = [t for _, t in hits]
        prompt = build_prompt(chunks, query)
        return hits, self._generate(prompt, max_gen or self.max_gen,
                                    temperature, rep_penalty)

    def _generate(self, prompt, max_gen, temperature, rep_penalty):
        """增量解码（复用 SSM 状态 + 窗口 KV），与 cluster._generate 一致。"""
        vocab = self.vocab
        vocab_size = vocab.vocab_size
        toks = [t for t in vocab.encode(prompt) if 0 < t < vocab_size]
        toks = toks[-(self.model.max_seq - max_gen - 1):]
        caches = self.model.create_cache(batch=1, device=self.device)
        logits = None
        for t in [vocab.SOS_TOKEN] + toks:
            logits = self.model.step(
                B.torch.tensor([t], dtype=B.torch.long, device=self.device), caches)

        gen = []
        for _ in range(max_gen):
            l = logits[0].clone()
            l[vocab.PAD_TOKEN] = -float("inf")
            if rep_penalty and rep_penalty != 1.0:
                for t in set(gen):
                    if l[t] < 0:
                        l[t] *= rep_penalty
                    else:
                        l[t] /= rep_penalty
            if temperature <= 0:
                tok = int(l.argmax().item())
            else:
                probs = B.F.softmax(l / temperature, dim=-1)
                tok = int(B.torch.multinomial(probs, 1).item())
            if tok == vocab.EOS_TOKEN:
                break
            if tok < 4:
                continue
            gen.append(tok)
            logits = self.model.step(
                B.torch.tensor([tok], dtype=B.torch.long, device=self.device), caches)
        return vocab.decode(gen)
