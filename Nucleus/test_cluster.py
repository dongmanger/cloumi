"""验证模型集群：路由 + 双模型增量解码端到端可跑。

运行（需 torch，项目根 g:\\Cloumi 下）：
    python Nucleus/test_cluster.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab, ByteVocab
from nucleus.text.cluster import ModelCluster, RuleRouter

torch.manual_seed(0)


def main():
    # 词表
    text_vocab = ChineseVocab(512)
    code_vocab = ByteVocab()
    print(f"text_vocab={text_vocab.vocab_size}  code_vocab={code_vocab.vocab_size}")

    # 字节级词表 round-trip
    sample_code = "def add(a, b):\n    return a + b  # 加法"
    rt = code_vocab.decode(code_vocab.encode(sample_code))
    assert rt == sample_code, f"ByteVocab round-trip 失败: {rt!r}"
    print("ByteVocab round-trip 通过")

    # 两个随机初始化模型（未训练，仅验证路由+解码链路）
    text_model = HelixLM(vocab_size=text_vocab.vocab_size, embed=64, num_layers=3,
                         max_seq=128, dropout=0.0, d_state=16, n_scales=2,
                         window=16, n_heads=4).eval()
    code_model = HelixLM(vocab_size=code_vocab.vocab_size, embed=32, num_layers=2,
                         max_seq=256, dropout=0.0, d_state=8, n_scales=2,
                         window=16, n_heads=4).eval()

    cluster = ModelCluster(text_model, code_model, text_vocab, code_vocab,
                           device="cpu", max_gen=32)

    # 路由测试
    cases = [
        ("你好", "text"),
        ("今天天气怎么样", "text"),
        ("帮我写一个python函数", "code"),
        ("写代码：冒泡排序", "code"),
        ("这段代码报错了", "code"),
        ("def foo():", "code"),
    ]
    print("\n=== 路由测试 ===")
    ok = True
    for q, expect in cases:
        got = cluster.route(q)
        mark = "OK" if got == expect else "FAIL"
        if got != expect:
            ok = False
        print(f"  [{mark}] '{q}' -> {got} (期望 {expect})")

    # 端到端生成测试
    print("\n=== 端到端 respond 测试 ===")
    for q in ["你好", "帮我写一个python函数"]:
        kind, out = cluster.respond(q, max_gen=8, temperature=0.0, rep_penalty=1.0)
        print(f"  '{q}' -> [{kind}] '{out}'")

    print("\n" + ("全部通过 ✅" if ok else "路由存在失败 ❌"))


if __name__ == "__main__":
    main()
