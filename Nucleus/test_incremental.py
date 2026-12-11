"""验证增量解码（step）与全量前向（forward）的数值一致性。

运行（需 torch，项目根 g:\\Cloumi 下）：
    python Nucleus/test_incremental.py

覆盖多种 Helix 配置（GQA/Engram/共享层/Hadamard/RouteGate/MLA/MoE），
以及端到端 generate vs generate_incremental（贪心）逐 token 对齐。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab
from train import generate, generate_incremental

torch.manual_seed(0)


def compare_logits(cfg_name, vocab_size=64, T=20, **kw):
    """全量 forward 与逐 token step 的 logits 最大绝对差。"""
    model = HelixLM(vocab_size=vocab_size, embed=32, num_layers=2, max_seq=64,
                    dropout=0.0, d_state=8, n_scales=2, window=8, n_heads=4, **kw)
    model.eval()
    B = 1
    seq = torch.randint(4, vocab_size, (B, T))
    full = model(seq)                                       # [B,T,vocab]
    caches = model.create_cache(batch=B)
    inc = torch.stack([model.step(seq[:, t], caches) for t in range(T)], dim=1)
    diff = (full - inc).abs().max().item()
    ok = diff < 1e-3
    print(f"{'OK  ' if ok else 'FAIL'}  {cfg_name:24s} max_abs_diff={diff:.3e}")
    return ok


def main():
    print("=== 逐 token step vs 全量 forward（logits 一致性）===")
    results = [
        compare_logits("default"),
        compare_logits("gqa", kv_heads=2),
        compare_logits("engram", use_engram=True, engram_slots=256),
        compare_logits("shared", shared_layers=True),
        compare_logits("shared+gqa", shared_layers=True, kv_heads=2),
        compare_logits("hadamard", use_hadamard=True),
        compare_logits("route_gate", use_route_gate=True),
        compare_logits("mla", use_mla=True, kv_rank=16),
        compare_logits("moe", use_moe=True, n_experts=4, moe_top_k=2),
    ]
    all_ok = all(results)

    print("\n=== 端到端 generate vs generate_incremental（贪心，逐 token 应一致）===")
    vocab = ChineseVocab(512)
    vs = vocab.size()
    model = HelixLM(vocab_size=vs, embed=64, num_layers=3, max_seq=64, dropout=0.0,
                    d_state=16, n_scales=2, window=16, n_heads=4).eval()
    for q in ["你好", "今天天气", "写代码"]:
        a = generate(model, vocab, vs, q, "cpu", max_gen=8, temperature=0.0, rep_penalty=1.0)
        b = generate_incremental(model, vocab, vs, q, "cpu", max_gen=8, temperature=0.0, rep_penalty=1.0)
        same = a == b
        all_ok = all_ok and same
        print(f"  '{q}' full='{a}' inc='{b}' {'一致' if same else '不一致!!'}")

    print("\n" + ("全部通过 ✅" if all_ok else "存在失败 ❌"))


if __name__ == "__main__":
    main()
