"""RAG 端到端测试：加载 text_model_v2 + 内置知识库，验证检索 + 生成闭环。

运行（项目根 g:\\Cloumi 下）：
    python nucleus/test_rag.py
    python nucleus/test_rag.py --model models/nucleus_helix_rag.pt
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text import backend as B
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab, ByteVocab
from nucleus.text.rag import RagAgent, build_prompt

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
        vocab_size=ckpt["vocab_size"], embed=ckpt["embed"], num_layers=ckpt["layers"],
        max_seq=ckpt["max_seq"], dropout=0.0,
        d_state=ckpt.get("d_state", 16), n_scales=ckpt.get("n_scales", 2),
        window=ckpt.get("window", 16), n_heads=ckpt.get("n_heads", 4),
        expand=ckpt.get("expand", 1), qkv_rank=ckpt.get("qkv_rank"),
        use_engram=ckpt.get("use_engram", False), use_hadamard=ckpt.get("use_hadamard", False),
        shared_layers=ckpt.get("shared_layers", False), kv_heads=ckpt.get("kv_heads"),
        use_mla=ckpt.get("use_mla", False), kv_rank=ckpt.get("kv_rank", 0),
        use_moe=ckpt.get("use_moe", False), n_experts=ckpt.get("n_experts", 8),
        moe_top_k=ckpt.get("moe_top_k", 2), moe_ffn_mult=ckpt.get("moe_ffn_mult", 4),
        use_route_gate=ckpt.get("use_route_gate", False), frozen_state=ckpt.get("frozen_state", False),
        state_bits=ckpt.get("state_bits", 8), early_exit_layers=ckpt.get("early_exit_layers") or None,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, vocab


def main():
    ap = argparse.ArgumentParser(description="RAG 端到端测试")
    ap.add_argument("--model", default=os.path.join(CKPT_DIR, "text_model_v2.pt"))
    ap.add_argument("--vocab", default="", help="词表 JSON（默认取 --model 的 .vocab.json）")
    args = ap.parse_args()

    device = "cpu"
    vocab_path = args.vocab or (args.model + ".vocab.json")
    model, vocab = load_model(args.model, vocab_path, device)

    agent = RagAgent(model, vocab, search=None, device=device)

    # 内置知识库：事实性知识条目
    knowledge = [
        "影响物质在溶剂中溶解度的四个因素是：温度、压力、溶剂的性质、溶质的性质。",
        "水的沸点是一百摄氏度，前提是标准大气压。",
        "地球绕太阳公转一周的时间是一年，大约三百六十五天。",
        "Python是一种高级编程语言，由Guido van Rossum在一九九一年发布。",
        "光在真空中的传播速度约为每秒三十万千米。",
    ]
    for k in knowledge:
        agent.add_knowledge(k)
    print(f"知识库已加载 {len(agent.kb)} 块")

    print("\n=== 检索测试（向量语义召回） ===")
    for q in ["影响溶解度的因素有哪些？", "水的沸点是多少度？",
              "地球公转一周要多久？", "Python哪一年发布的？", "光速有多快？"]:
        hits = agent.retrieve(q)
        top = hits[0] if hits else None
        print(f"  '{q}' -> [{top[0]:.3f}] {top[1][:40]}..." if top else f"  '{q}' -> (无命中)")

    print("\n=== prompt 拼装测试 ===")
    hits = agent.retrieve("影响溶解度的因素有哪些？")
    print("  " + build_prompt([t for _, t in hits[:2]], "影响溶解度的因素有哪些？").replace("\n", " | "))

    print("\n=== 生成测试（贪心） ===")
    for q in ["影响溶解度的因素有哪些？", "水的沸点是多少度？", "Python哪一年发布的？"]:
        hits, ans = agent.respond(q, max_gen=80, temperature=0.0, rep_penalty=1.0)
        print(f"  '{q}' -> {ans}\n")


if __name__ == "__main__":
    main()
