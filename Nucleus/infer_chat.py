# -*- coding: utf-8 -*-
"""Cloumi-V1-Quark-6.5M-chat 模型推理脚本（独立版，不依赖 train.py）。

用法（在 g:\\Cloumi 下，WSL 的 rocm-env python 或任意装了 torch 的环境）：
    /opt/rocm-env/bin/python Nucleus/infer_chat.py                     # 交互式对话
    /opt/rocm-env/bin/python Nucleus/infer_chat.py 你好 你是谁 1加1等于几  # 命令行逐条问答
    /opt/rocm-env/bin/python Nucleus/infer_chat.py --temp 0.8 讲个笑话    # 指定采样温度（0=贪心）
    /opt/rocm-env/bin/python Nucleus/infer_chat.py --ckpt 别的模型.pt      # 换模型

依赖：nucleus.text 完整包（本仓库）+ Cloumi-V1-Quark-6.5M-chat.pt + .vocab.json。
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch

from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab

PAD, UNK, SOS, EOS = 0, 1, 2, 3

# 默认模型：g:\Cloumi\Cloumi-V1-Quark-6.5M-chat.pt
DEFAULT_CKPT = os.path.abspath(os.path.join(HERE, "..", "Cloumi-V1-Quark-6.5M-chat.pt"))


@torch.no_grad()
def generate(model, vocab, vocab_size, text, device="cpu",
             max_gen=64, temperature=0.3, rep_penalty=1.5):
    """增量解码：复用 SSM 状态与窗口 KV，O(1) 每步（长输出不退化）。"""
    model.eval()
    toks = [t for t in vocab.encode(text) if 0 < t < vocab_size]
    caches = model.create_cache(batch=1, device=device)
    logits = None
    for t in [SOS] + toks:
        logits = model.step(torch.tensor([t], dtype=torch.long, device=device), caches)

    gen = []
    for _ in range(max_gen):
        l = logits[0].clone()
        l[PAD] = -float("inf")
        # 重复惩罚：已生成 token 的 logits 降权，抑制贪心/采样下的重复循环
        if rep_penalty and rep_penalty != 1.0:
            for t in set(gen):
                l[t] = l[t] * rep_penalty if l[t] < 0 else l[t] / rep_penalty
        if temperature <= 0:
            tok = int(l.argmax().item())
        else:
            probs = torch.softmax(l / temperature, dim=-1)
            tok = int(torch.multinomial(probs, 1).item())
        if tok == EOS:
            break
        # 跳过 PAD/UNK/SOS 等特殊 token，避免污染输出
        if tok < 4:
            continue
        gen.append(tok)
        logits = model.step(torch.tensor([tok], dtype=torch.long, device=device), caches)

    return vocab.decode(gen)


def main():
    p = argparse.ArgumentParser(description="Cloumi-V1-Quark-6.5M-chat 推理")
    p.add_argument("questions", nargs="*", help="要问答的问题列表（不传则交互式）")
    p.add_argument("--ckpt", default=DEFAULT_CKPT, help="模型路径（.pt）")
    p.add_argument("--temp", type=float, default=0.3, help="采样温度（0=贪心）")
    p.add_argument("--max-gen", type=int, default=64, help="最大生成长度")
    p.add_argument("--rep-penalty", type=float, default=1.5, help="重复惩罚系数")
    args = p.parse_args()

    ckpt = args.ckpt
    vocab_path = ckpt + ".vocab.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[加载] {ckpt}")
    model = HelixLM.from_checkpoint(ckpt, device=device)
    model.eval()
    vocab = ChineseVocab.from_vocab_file(vocab_path)
    vocab_size = getattr(model, "vocab_size", None) or vocab.vocab_size
    n_params = sum(x.numel() for x in model.parameters())
    print(f"[就绪] 设备={device} vocab={vocab_size} 参数={n_params:,} temp={args.temp}")

    if args.questions:
        for q in args.questions:
            a = generate(model, vocab, vocab_size, q, device,
                         max_gen=args.max_gen, temperature=args.temp,
                         rep_penalty=args.rep_penalty)
            print(f"\nQ: {q}\nA: {a}")
    else:
        print("输入问题开始对话（Ctrl+C 退出）：")
        while True:
            try:
                q = input("\n你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break
            if not q:
                continue
            a = generate(model, vocab, vocab_size, q, device,
                         max_gen=args.max_gen, temperature=args.temp,
                         rep_penalty=args.rep_penalty)
            print(f"Cloumi: {a}")


if __name__ == "__main__":
    main()
