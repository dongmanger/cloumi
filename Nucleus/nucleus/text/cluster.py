"""模型集群：文本理解模型 + 代码模型 + 路由。

设计（对齐「模型集群」目标）：
- text_model：纯文本模型，负责理解文本含义并做一般对话（中文 char 词表）。
- code_model：代码模型，只负责写代码（byte 级词表，输出头极小、生成快）。
- router：判断输入是否「写代码」请求，命中则交给 code_model，否则 text_model。

两个模型都复用 HelixLM 的增量解码（step + create_cache），生成 O(N) 而非 O(N²)。
"""
from . import backend as B


class RuleRouter:
    """规则路由器（占位实现）：关键词/模式判断是否为「写代码」请求。

    后续可用训练好的意图分类器（例如 text_model 输出路由标签）替换，
    接口保持 route(text) -> "code" | "text" 即可。
    """

    CODE_KEYWORDS = (
        "写代码", "写个代码", "代码怎么写", "帮我写代码", "编程",
        "写程序", "写个脚本", "写个函数", "函数", "算法", "爬虫",
        "python", "java", "javascript", "js", "c++", "golang", "sql",
        "def ", "import ", "class ", "实现一个", "接口", "报错",
        "列表", "数组", "字典", "查询", "排序", "去重", "求和", "递归",
        "遍历", "冒泡", "斐波那契", "素数",
    )
    CODE_PATTERNS = ("```", "def ", "import ", "class ", "print(", "return ")

    def route(self, text: str) -> str:
        t = text.lower()
        for kw in self.CODE_KEYWORDS:
            if kw in t:
                return "code"
        for p in self.CODE_PATTERNS:
            if p in t:
                return "code"
        return "text"


class ModelCluster:
    """双模型集群：路由 + 增量解码生成。"""

    def __init__(self, text_model, code_model, text_vocab, code_vocab,
                 router=None, device=None, max_gen=128):
        self.text_model = text_model
        self.code_model = code_model
        self.text_vocab = text_vocab
        self.code_vocab = code_vocab
        self.router = router or RuleRouter()
        self.device = device if device is not None else next(text_model.parameters()).device
        self.max_gen = max_gen

    def route(self, text: str) -> str:
        """返回 "code" 或 "text"。"""
        return self.router.route(text)

    @B.torch.no_grad()
    def respond(self, text, max_gen=None, temperature=0.6, rep_penalty=1.5):
        """路由 + 生成，返回 (kind, 生成的文本)。kind ∈ {"code", "text"}。"""
        kind = self.route(text)
        model = self.code_model if kind == "code" else self.text_model
        vocab = self.code_vocab if kind == "code" else self.text_vocab
        return kind, self._generate(model, vocab, text,
                                    max_gen or self.max_gen, temperature, rep_penalty)

    def _generate(self, model, vocab, text, max_gen, temperature, rep_penalty):
        """增量解码（复用 SSM 状态 + 窗口 KV），与 train.py 的 generate_incremental 一致。"""
        model.eval()
        vocab_size = vocab.vocab_size
        toks = [t for t in vocab.encode(text) if 0 < t < vocab_size]
        caches = model.create_cache(batch=1, device=self.device)
        # 预填充：[SOS] + input，最后一步 logits 预测首个生成 token
        logits = None
        for t in [vocab.SOS_TOKEN] + toks:
            logits = model.step(B.torch.tensor([t], dtype=B.torch.long, device=self.device), caches)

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
            logits = model.step(B.torch.tensor([tok], dtype=B.torch.long, device=self.device), caches)
        return vocab.decode(gen)
