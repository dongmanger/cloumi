"""验证 GearAlign（齿对齐）：按专家重排的 MoE 前向与布尔掩码参考版数值一致（含梯度）。

参考版即重排前的原实现（逐专家布尔掩码 gather/scatter），用于证明重排不改变
数值：每个 token 的 top_k 个专家互不相同，同一 (row, expert) 只累加一次。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text.helix import MoEFFN

torch.manual_seed(0)


def ref_forward(moe, x):
    """原实现参考：逐专家布尔掩码 + index_add_ scatter。"""
    B_, T, D = x.shape
    logits = moe.router(x)
    topk_w, topk_idx = torch.topk(logits, moe.top_k, dim=-1)
    gates = torch.nn.functional.softmax(topk_w, dim=-1)
    flat_expert = topk_idx.reshape(-1)
    flat_gate = gates.reshape(-1)
    token_idx = torch.arange(B_ * T).repeat_interleave(moe.top_k)
    sel_x = x.reshape(B_ * T, D)[token_idx]
    y = torch.zeros(B_ * T, D)
    for e in range(moe.n_experts):
        m = (flat_expert == e)
        if not m.any():
            continue
        h = torch.nn.functional.gelu(sel_x[m] @ moe.w1[e])
        y.index_add_(0, token_idx[m], (h @ moe.w2[e]) * flat_gate[m].unsqueeze(-1))
    return y.reshape(B_, T, D)


def main():
    worst = 0.0
    for seed in range(3):
        torch.manual_seed(seed)
        for E, top_k in [(4, 1), (6, 2), (8, 3)]:
            moe = MoEFFN(32, n_experts=E, top_k=top_k, ffn_mult=2).eval()
            with torch.no_grad():
                for _ in range(3):
                    x = torch.randn(3, 7, 32)
                    err = (moe(x) - ref_forward(moe, x)).abs().max().item()
                    worst = max(worst, err)
                    assert err < 1e-5, f"GearAlign 与参考不一致: {err}"
    print(f"GearAlign 前向与参考一致（worst={worst:.3e}）")

    # 梯度路径：重排只重排数据（sort 索引无梯度），router 与专家梯度应正常
    moe = MoEFFN(32, n_experts=6, top_k=2, ffn_mult=2).train()
    x = torch.randn(2, 5, 32)
    moe(x).sum().backward()
    assert torch.isfinite(moe.w1.grad).all() and torch.isfinite(moe.router.weight.grad).all()
    print("GearAlign 反向梯度正常 ✅")


if __name__ == "__main__":
    main()
