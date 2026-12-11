"""端到端验证：加载训练好的文本模型 + 3M 代码模型，路由 + 增量生成。

运行（项目根 g:\\Cloumi 下）：
    python nucleus/test_e2e.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text import backend as B
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab, ByteVocab
from nucleus.text.cluster import ModelCluster, RuleRouter

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(os.path.dirname(HERE), "checkpoints")


def load_vocab(vocab_path):
    with open(vocab_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(vocab_path)
    return ChineseVocab.from_vocab_file(vocab_path)


def load_model(pt_path, vocab_path, device):
    ckpt = B.torch.load(pt_path, map_location=device)
    vocab = load_vocab(vocab_path)
    model = HelixLM(
        vocab_size=ckpt["vocab_size"],
        embed=ckpt["embed"],
        num_layers=ckpt["layers"],
        max_seq=ckpt["max_seq"],
        dropout=0.0,
        d_state=ckpt.get("d_state", 16),
        n_scales=ckpt.get("n_scales", 2),
        window=ckpt.get("window", 16),
        n_heads=ckpt.get("n_heads", 4),
        expand=ckpt.get("expand", 1),
        qkv_rank=ckpt.get("qkv_rank"),
        use_engram=ckpt.get("use_engram", False),
        use_hadamard=ckpt.get("use_hadamard", False),
        shared_layers=ckpt.get("shared_layers", False),
        kv_heads=ckpt.get("kv_heads"),
        use_mla=ckpt.get("use_mla", False),
        kv_rank=ckpt.get("kv_rank", 0),
        use_moe=ckpt.get("use_moe", False),
        n_experts=ckpt.get("n_experts", 8),
        moe_top_k=ckpt.get("moe_top_k", 2),
        moe_ffn_mult=ckpt.get("moe_ffn_mult", 4),
        use_route_gate=ckpt.get("use_route_gate", False),
        frozen_state=ckpt.get("frozen_state", False),
        state_bits=ckpt.get("state_bits", 8),
        early_exit_layers=ckpt.get("early_exit_layers") or None,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, vocab


def main():
    device = "cpu"
    text_model, text_vocab = load_model(
        os.path.join(CKPT_DIR, "text_model.pt"),
        os.path.join(CKPT_DIR, "text_model.pt.vocab.json"), device)
    code_model, code_vocab = load_model(
        os.path.join(CKPT_DIR, "code_model_v2.pt"),
        os.path.join(CKPT_DIR, "code_model_v2.pt.vocab.json"), device)

    n_text = sum(p.numel() for p in text_model.parameters())
    n_code = sum(p.numel() for p in code_model.parameters())
    print(f"text_model: {n_text:,} 参数  vocab={text_vocab.vocab_size}")
    print(f"code_model: {n_code:,} 参数  vocab={code_vocab.vocab_size}")

    cluster = ModelCluster(text_model, code_model, text_vocab, code_vocab,
                           device=device, max_gen=64)

    print("\n=== 路由测试 ===")
    for q in ["你好", "今天天气怎么样", "帮我写一个python函数", "写代码：冒泡排序",
              "这段代码报错了", "用SQL查一下用户表"]:
        print(f"  '{q}' -> {cluster.route(q)}")

    print("\n=== 端到端生成（文本：采样） ===")
    for q in ["你好，你是谁？", "今天天气怎么样？"]:
        kind, out = cluster.respond(q, max_gen=48, temperature=0.6, rep_penalty=1.2)
        print(f"  [{kind}] '{q}' -> {out}")

    print("\n=== 端到端生成（代码：贪心解码） ===")
    for q in ["帮我写一个python冒泡排序函数", "帮我写一个sql查询users表全部数据",
              "写一个计算斐波那契数的函数", "用SQL查询用户表中的所有记录"]:
        kind, out = cluster.respond(q, max_gen=150, temperature=0.0, rep_penalty=1.0)
        print(f"  [{kind}] '{q}' ->\n{out}\n")


if __name__ == "__main__":
    main()
