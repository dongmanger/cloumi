"""把旧 checkpoint 的 tok_emb / out_head resize 到新 BPE 词表（A 方案切换）。

用法（在项目根 g:\\Cloumi 下）：
    python Nucleus/resize_vocab.py --ckpt models/pretrain_30m_e3.shard005.pt \
        --new-vocab models/vocab_bpe_8k.json --save models/pretrain_30m_bpe_init.pt

策略：
- 特殊 token 0-3（pad/unk/sos/eos）直接复用旧权重；
- 新词表的单字符 token：复用旧词表同字符的 embedding；
- 新词表的子词 token（多字符合并）：取组成字符旧 embedding 的均值；
- 旧词表无对应字符的新 token：随机小值（std=0.02）初始化。
"""
import os
import json
import argparse
import importlib.util

import torch

# 直接加载 vocab.py（纯标准库），绕过 nucleus 包 __init__（会连带 backend）。
_VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "nucleus", "text", "vocab.py")
_spec = importlib.util.spec_from_file_location("cloumi_vocab", _VOCAB_PATH)
_vocab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vocab)
BPEVocab = _vocab.BPEVocab
ChineseVocab = _vocab.ChineseVocab
ByteVocab = _vocab.ByteVocab


def load_old_vocab(path):
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "bpe":
        return BPEVocab.from_vocab_file(path)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


def _token_chars(vocab, tok):
    """返回 token 对应的字符序列（BPE 子词展开为多字符；字符级返回单字符）。"""
    if isinstance(vocab, BPEVocab):
        return vocab.decode([tok])
    if isinstance(vocab, ChineseVocab):
        return vocab.idx2char.get(tok, "")
    return ""


def resize_weight(old_w, old_vocab, new_vocab, embed):
    """old_w: [vocab_old, embed] -> [vocab_new, embed]。"""
    new_w = torch.zeros(new_vocab.size(), embed, dtype=old_w.dtype)
    for t in range(4):                      # 特殊 token 复用
        new_w[t] = old_w[t]
    old_char2idx = getattr(old_vocab, "char2idx", {})
    for t in range(4, new_vocab.size()):
        chars = _token_chars(new_vocab, t)
        idxs = [old_char2idx[ch] for ch in chars if ch in old_char2idx]
        if idxs:
            new_w[t] = old_w[idxs].mean(dim=0)   # 组成字符旧 embedding 均值
        else:
            new_w[t].normal_(mean=0.0, std=0.02)  # 旧词表无对应字符
    return new_w


def main():
    p = argparse.ArgumentParser(description="resize 旧 checkpoint 到新 BPE 词表")
    p.add_argument("--ckpt", required=True, help="旧 checkpoint（.pt，需同目录 .vocab.json）")
    p.add_argument("--new-vocab", required=True, help="新 BPE 词表（.vocab.json）")
    p.add_argument("--save", required=True, help="输出 checkpoint 路径（.pt）")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    old_vocab = load_old_vocab(args.ckpt + ".vocab.json")
    new_vocab = BPEVocab.from_vocab_file(args.new_vocab)

    sd = ckpt["state_dict"]
    embed = sd["tok_emb.weight"].shape[1]
    print(f"[resize] 旧词表={old_vocab.size()} -> 新词表={new_vocab.size()}  embed={embed}")

    for key in ("tok_emb.weight", "out_head.weight"):
        if key not in sd:
            print(f"[警告] 缺少 {key}，跳过")
            continue
        old_w = sd[key]
        sd[key] = resize_weight(old_w, old_vocab, new_vocab, embed)
        print(f"[resize] {key}: {list(old_w.shape)} -> {list(sd[key].shape)}")

    ckpt["vocab_size"] = new_vocab.size()
    torch.save(ckpt, args.save)
    new_vocab.save_vocab(args.save + ".vocab.json")
    print(f"[保存] {args.save}  (+ .vocab.json)")


if __name__ == "__main__":
    main()
