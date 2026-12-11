"""训练字符级 BPE 子词词表（A 方案：提升 token 效率）。

从语料统计高频相邻符号对，贪心合并到目标词表大小，产出 BPEVocab 的
.vocab.json（type="bpe"），供 train.py --vocab-file 直接加载。

用法（在项目根 g:\\Cloumi 下）：
    python Nucleus/train_bpe_vocab.py --data dataset/train_mixed.csv \
        --vocab-size 8192 --save models/vocab_bpe_8k.json

说明：
- 采用朴素 BPE（每次合并重扫语料统计 pair 频率），正确优先；
  用 --max-chars 抽样限流控制耗时（一次性离线任务）。
- 基础符号 = 语料中出现的 Unicode 字符（中文单字 + ASCII + 符号）。
"""
import os
import json
import csv
import argparse
import importlib.util
from collections import Counter

# vocab.py 是纯标准库模块，但经 nucleus 包导入会连带 backend（import torch）。
# 这里直接从文件路径加载，绕过包 __init__，让离线词表训练不依赖 torch。
_VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "nucleus", "text", "vocab.py")
_spec = importlib.util.spec_from_file_location("cloumi_vocab", _VOCAB_PATH)
_vocab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vocab)
BPEVocab = _vocab.BPEVocab


def load_texts(data_paths, max_chars):
    """逐行产出文本（jsonl/csv/纯文本，可多文件）。

    max_chars 是「每个文件」的抽样字符上限（多文件时各抽一份，保证
    中文/代码语料都被覆盖，而不是被第一个文件吃满全部配额）。
    """
    texts = []

    def _load_one(data_path, limit):
        total = 0
        if data_path.endswith(".jsonl"):
            with open(data_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("input", "") + obj.get("output", "")
                    texts.append(text)
                    total += len(text)
                    if limit and total >= limit:
                        return
        elif data_path.endswith(".csv"):
            with open(data_path, encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    text = (row.get("input") or "") + (row.get("output") or "")
                    texts.append(text)
                    total += len(text)
                    if limit and total >= limit:
                        return
        else:
            with open(data_path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    texts.append(line.rstrip("\n"))
                    total += len(texts[-1])
                    if limit and total >= limit:
                        return

    for data_path in data_paths:
        _load_one(data_path, max_chars)
    return texts


def train_bpe(texts, vocab_size, min_freq=2):
    """朴素 BPE：基础字符 -> 反复合并最高频相邻 pair，返回 (chars, merges)。"""
    # 1. 基础字符（按码点排序，保证跨进程确定性）
    char_counter = Counter()
    for t in texts:
        char_counter.update(t)
    chars = sorted(char_counter.keys())
    char_to_id = {c: i + 4 for i, c in enumerate(chars)}

    # 2. 初始 id 序列
    id_seqs = [[char_to_id[c] for c in t] for t in texts]

    # 3. 迭代合并
    merges = []
    cur_vocab = 4 + len(chars)
    while cur_vocab < vocab_size:
        pair_freq = Counter()
        for ids in id_seqs:
            for i in range(len(ids) - 1):
                pair_freq[(ids[i], ids[i + 1])] += 1
        if not pair_freq:
            break
        (best_pair, freq), = pair_freq.most_common(1)
        if freq < min_freq:
            break
        new_id = cur_vocab
        merges.append(best_pair)
        # 合并所有 best_pair
        next_seqs = []
        for ids in id_seqs:
            merged = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            next_seqs.append(merged)
        id_seqs = next_seqs
        cur_vocab += 1
    return chars, merges


def main():
    p = argparse.ArgumentParser(description="训练字符级 BPE 子词词表")
    p.add_argument("--data", required=True, help="语料路径（jsonl/csv/纯文本，多个用逗号分隔）")
    p.add_argument("--vocab-size", type=int, default=8192, help="目标词表大小（含 4 特殊 token）")
    p.add_argument("--max-chars", type=int, default=2_000_000, help="每个文件的抽样字符上限（0=不限）")
    p.add_argument("--min-freq", type=int, default=2, help="pair 最小频率，低于则停止合并")
    p.add_argument("--save", required=True, help="词表保存路径（.vocab.json）")
    args = p.parse_args()

    texts = load_texts([p.strip() for p in args.data.split(",") if p.strip()], args.max_chars)
    total_chars = sum(len(t) for t in texts)
    print(f"[语料] {len(texts)} 条 / {total_chars} 字符")

    chars, merges = train_bpe(texts, args.vocab_size, args.min_freq)
    vocab = BPEVocab(chars, merges)
    print(f"[词表] vocab_size={vocab.vocab_size}  基础字符={len(chars)}  merges={len(merges)}")

    # roundtrip 校验：编码再解码应还原原文
    sample = texts[0][:200] if texts else ""
    enc = vocab.encode(sample)
    dec = vocab.decode(enc)
    ok = "PASS" if dec == sample else "FAIL"
    compression = (1 - len(enc) / len(sample)) * 100 if sample else 0
    print(f"[校验] 往返 {ok}  token={len(enc)} 字符={len(sample)}  压缩率={compression:.1f}%")

    vocab.save_vocab(args.save)
    print(f"[保存] {args.save}")


if __name__ == "__main__":
    main()
