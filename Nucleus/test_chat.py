"""宿主机对话质量验证：加载 Helix checkpoint，跑一批真实用例。

用 float 原始权重（非量化），验证训练出的模型对话质量，
重点排查「答非所问」。输出每个 input -> output 供人工评估。

用法（在 g:\\Cloumi 下，WSL 的 rocm-env python）：
    /opt/rocm-env/bin/python Nucleus/test_chat.py --ckpt models/nucleus_helix_v1.pt
"""
import os
import sys
import argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nucleus.text.vocab import ChineseVocab
from nucleus.text.helix import HelixLM

SOS = ChineseVocab.SOS_TOKEN
EOS = ChineseVocab.EOS_TOKEN
PAD = ChineseVocab.PAD_TOKEN


def infer_meta(sd):
    vocab = int(sd["tok_emb.weight"].shape[0])
    embed = int(sd["tok_emb.weight"].shape[1])
    layers = 0
    while f"layers.{layers}.in_proj.weight" in sd:
        layers += 1
    d_inner = int(sd["layers.0.in_proj.weight"].shape[0]) // 2
    d_state = (int(sd["layers.0.ssm.x_proj.weight"].shape[0]) - d_inner) // 2
    n_scales = int(sd["layers.0.ssm.A_log"].shape[0])
    qkv_rank = int(sd["layers.0.q_down.weight"].shape[0])
    return dict(vocab=vocab, embed=embed, layers=layers, d_inner=d_inner,
                d_state=d_state, n_scales=n_scales, qkv_rank=qkv_rank)


@torch.no_grad()
def generate(model, vocab, vocab_size, text, max_gen=32, temperature=0.6, rep_penalty=1.5):
    model.eval()
    toks = [t for t in vocab.encode(text) if 0 < t < vocab_size]
    x = torch.tensor([[SOS] + toks], dtype=torch.long)
    gen = []
    for _ in range(max_gen):
        if x.size(1) > model.max_seq - 1:
            x = x[:, -(model.max_seq - 1):]
        logits = model(x)[0, -1]
        logits[PAD] = -float("inf")
        if rep_penalty and rep_penalty != 1.0:
            for t in set(gen):
                if logits[t] < 0:
                    logits[t] *= rep_penalty
                else:
                    logits[t] /= rep_penalty
        if temperature <= 0:
            tok = int(logits.argmax().item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            tok = int(torch.multinomial(probs, 1).item())
        if tok == EOS:
            break
        if tok < 4:
            continue
        gen.append(tok)
        x = torch.cat([x, torch.tensor([[tok]], dtype=torch.long)], dim=1)
    return vocab.decode(gen)


def main():
    p = argparse.ArgumentParser(description="宿主机对话质量验证")
    p.add_argument("--ckpt", default="models/nucleus_helix_v1.pt")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-gen", type=int, default=32)
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    meta = infer_meta(sd)

    n_heads = int(ckpt.get("n_heads", 4))
    window = int(ckpt.get("window", 16))
    expand = int(ckpt.get("expand", 1))
    max_seq = int(ckpt.get("max_seq", 96))
    qkv_rank = ckpt.get("qkv_rank") or meta["qkv_rank"]
    use_engram = bool(ckpt.get("use_engram", False))
    use_hadamard = bool(ckpt.get("use_hadamard", False))
    shared_layers = bool(ckpt.get("shared_layers", False))

    vocab = ChineseVocab.from_vocab_file(args.ckpt + ".vocab.json")

    model = HelixLM(
        vocab_size=meta["vocab"], embed=meta["embed"], num_layers=meta["layers"],
        max_seq=max_seq, dropout=0.0,
        d_state=meta["d_state"], n_scales=meta["n_scales"], window=window,
        n_heads=n_heads, expand=expand, qkv_rank=qkv_rank,
        use_engram=use_engram, use_hadamard=use_hadamard,
        shared_layers=shared_layers,
    )
    model.load_state_dict(sd)
    model.eval()

    n_params = sum(x.numel() for x in model.parameters())
    print(f"模型: {args.ckpt}")
    print(f"超参: vocab={meta['vocab']} embed={meta['embed']} layers={meta['layers']} "
          f"d_state={meta['d_state']} d_inner={meta['d_inner']} n_heads={n_heads} "
          f"window={window} 参数={n_params:,}")
    print(f"采样: temperature={args.temperature}  max_gen={args.max_gen}")
    print("=" * 60)

    tests = [
        # 寒暄（本次数据升级的核心目标）
        "你好", "早上好", "晚上好", "晚安", "在吗", "再见", "谢谢", "对不起",
        # 身份
        "你是谁", "你叫什么名字", "你能做什么", "你是什么",
        # 指令 / 知识
        "今天天气怎么样", "讲个笑话", "给我讲个故事", "什么是人工智能",
        # 心情 / 闲聊
        "我今天很开心", "我心情不好", "你好吗", "吃饭了吗",
    ]
    for t in tests:
        out = generate(model, vocab, meta["vocab"], t,
                       max_gen=args.max_gen, temperature=args.temperature)
        print(f"Q: {t}")
        print(f"A: {out}")
        print("-" * 60)


if __name__ == "__main__":
    main()
