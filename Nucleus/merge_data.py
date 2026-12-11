"""合并去重中文对话数据，输出 conversations_merged.csv。

运行：
    python Nucleus/merge_data.py
"""
import os
import csv
import json

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")

FILES = [
    "esp32_chat.csv",
    "conversations_zh.csv",
    "conversations_zh_clean.csv",
    "conversations_zh_expanded.csv",
    "conversations_zh_v2.csv",
    "conversations_zh_backup.csv",
    "conversations_zh.jsonl",
    "alpaca_zh_len96.csv",
]


def load(path):
    data = []
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                inp = (o.get("input") or "").strip()
                out = (o.get("output") or "").strip()
                if inp and out:
                    data.append((inp, out))
    else:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inp and out:
                    data.append((inp, out))
    return data


def main():
    seen = set()
    merged = []
    for name in FILES:
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print(f"  跳过（不存在）: {name}")
            continue
        data = load(path)
        added = 0
        for inp, out in data:
            key = (inp, out)
            if key not in seen:
                seen.add(key)
                merged.append((inp, out))
                added += 1
        print(f"  {name}: {len(data)} 条，新增 {added} 条")

    out_path = os.path.join(DATA_DIR, "conversations_merged.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "output"])
        w.writerows(merged)
    print(f"合并完成：共 {len(merged)} 条 -> {out_path}")


if __name__ == "__main__":
    main()
