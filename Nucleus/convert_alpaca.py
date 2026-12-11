"""把 alpaca 中文指令数据（alpaca_zh.json）转成 input/output 短问答 CSV。

alpaca 格式：instruction(任务) / input(可选上下文) / output(回答)。
转成现有对话格式：instruction[+\\n+input] -> input，output -> output。

过滤过长样本，使 input+output 总字符满足 max_seq=96 约束
（字符级词表约 1 字 1 token，另留 SOS/EOS 与余量）。
"""
import os
import json
import csv

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
SRC = os.path.join(DATA_DIR, "alpaca_zh.json")
OUT = os.path.join(DATA_DIR, "alpaca_zh_len96.csv")
MAX_LEN = 94   # input+output 总字符上限（+SOS/EOS <= 96）


def main():
    with open(SRC, encoding="utf-8") as f:
        rows = json.load(f)

    seen = set()
    kept = []
    for o in rows:
        inst = (o.get("instruction") or "").strip()
        inp = (o.get("input") or "").strip()
        out = (o.get("output") or "").strip()
        q = f"{inst}\n{inp}".strip() if inp else inst
        if not q or not out:
            continue
        if len(q) + len(out) > MAX_LEN:
            continue
        key = (q, out)
        if key in seen:
            continue
        seen.add(key)
        kept.append((q, out))

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input", "output"])
        w.writerows(kept)

    print(f"原始 {len(rows)} 条 -> 过滤后 {len(kept)} 条 -> {OUT}")


if __name__ == "__main__":
    main()
