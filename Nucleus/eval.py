"""固定评测集：量化每次模型改动前后的能力变化。

代码模型：给定 prompt 生成代码，与参考答案做归一化相似度评分（0~1）。
文本模型：给定 prompt 生成回复，打印供人工判断（无严格参考答案）。

运行（项目根 g:\\Cloumi 下）：
    py -3.10 nucleus/eval.py [code_pt] [code_vocab] [text_pt] [text_vocab]
默认加载 checkpoints/ 下的 code_model_v2.pt 与 text_model.pt。
"""
import os
import sys
import difflib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text import backend as B
from nucleus.text.cluster import ModelCluster
from test_e2e import load_model

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(os.path.dirname(HERE), "checkpoints")


# (prompt, 参考答案)
CODE_CASES = [
    ("帮我写一个python冒泡排序函数",
     "def bubble_sort(lst):\n    n = len(lst)\n    for i in range(n):\n        for j in range(n - i - 1):\n            if lst[j] > lst[j + 1]:\n                lst[j], lst[j + 1] = lst[j + 1], lst[j]\n    return lst"),
    ("帮我写一个sql查询users表全部数据", "SELECT * FROM users;"),
    ("用SQL查询用户表中的所有记录", "SELECT * FROM users;"),
    ("写一个计算斐波那契数的函数",
     "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)"),
    ("帮我写一个js的add函数", "function add(a, b) {\n  return a + b;\n}"),
    ("sql统计users表有多少行", "SELECT COUNT(*) FROM users;"),
    ("帮我写一个sql按年龄从大到小排序", "SELECT * FROM users ORDER BY age DESC;"),
    ("写一个判断素数的函数",
     "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True"),
    ("帮我写一个列表去重", "lst = [1, 2, 2, 3]\nprint(list(set(lst)))"),
    ("帮我写一个js数组求和", "const sum = arr.reduce((a, b) => a + b, 0);"),
]

TEXT_CASES = [
    "你好",
    "你是谁",
    "你能做什么",
    "1加1等于几",
    "我不开心",
    "给我点建议",
    "讲个笑话",
]


def norm(s):
    return "".join(s.split())


def similarity(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def main():
    code_pt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CKPT_DIR, "code_model_v2.pt")
    code_vocab = sys.argv[2] if len(sys.argv) > 2 else code_pt + ".vocab.json"
    text_pt = sys.argv[3] if len(sys.argv) > 3 else os.path.join(CKPT_DIR, "text_model.pt")
    text_vocab = sys.argv[4] if len(sys.argv) > 4 else text_pt + ".vocab.json"

    device = "cpu"
    code_model, code_vocab = load_model(code_pt, code_vocab, device)
    text_model, text_vocab = load_model(text_pt, text_vocab, device)
    cluster = ModelCluster(text_model, code_model, text_vocab, code_vocab,
                           device=device, max_gen=160)

    print("=== 代码评测 ===")
    total, n = 0.0, 0
    for prompt, expected in CODE_CASES:
        kind, out = cluster.respond(prompt, max_gen=160, temperature=0.0, rep_penalty=1.0)
        s = similarity(out, expected)
        total += s
        n += 1
        tag = "OK" if s >= 0.9 else ("~" if s >= 0.5 else "X")
        print(f"[{tag} {s:.2f}] {prompt}")
        print(f"     -> {out.strip().splitlines()[0][:70] if out.strip() else '(空)'}")
    print(f"代码平均相似度: {total / n:.3f}")

    print("\n=== 文本评测 ===")
    for prompt in TEXT_CASES:
        kind, out = cluster.respond(prompt, max_gen=80, temperature=0.6, rep_penalty=1.2)
        print(f"[{kind}] {prompt} -> {out.strip()}")


if __name__ == "__main__":
    main()
