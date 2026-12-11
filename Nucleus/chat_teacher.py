import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nucleus.text.helix import HelixLM
from train import load_vocab_file, generate_incremental

CKPT = "models/nucleus_helix_teacher_v2.pt"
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
    "我不开心",
    "讲个笑话",
    "早上好",
    "再见",
]

for q in questions:
    out = generate_incremental(model, vocab, vocab_size, q, device,
                               max_gen=32, temperature=0.0, rep_penalty=1.5)
    print(f"Q: {q}\nA: {out}\n")
