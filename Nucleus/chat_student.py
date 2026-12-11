import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text.helix import HelixLM
from nucleus.text.arith import try_arith
from train import load_vocab_file, generate_incremental

CKPT = "models/esp32_helix_v5_kd.pt"
device = "cpu"

model = HelixLM.from_checkpoint(CKPT, device=device)
model.eval()
vocab = load_vocab_file(CKPT + ".vocab.json")
vocab_size = model.vocab_size if hasattr(model, "vocab_size") else 2200

questions = [
    "你好",
    "你是谁",
    "你能做什么",
    "1加1等于几",
    "3乘4等于多少",
    "10减3等于几",
    "我不开心",
    "讲个笑话",
    "中国的首都是哪里",
    "早上好",
    "再见",
]

for q in questions:
    ans = try_arith(q)
    if ans is not None:
        print(f"Q: {q}\nA: {ans}  [算术兜底]\n")
        continue
    out = generate_incremental(model, vocab, vocab_size, q, device,
                               max_gen=32, temperature=0.6, rep_penalty=1.5)
    print(f"Q: {q}\nA: {out}\n")
