"""eval_ckpt.py：评估 Helix checkpoint 的 val loss（训练进行中可随时查进度）。

训练进程的 stdout 是块缓冲的，日志可能滞后；本脚本直接从 checkpoint 文件
（每次 val 创新低都会落盘）读当前最佳模型，用编码缓存快速算 val loss。

用法（WSL，项目根 g:\\Cloumi 下）：
    /opt/rocm-env/bin/python Nucleus/eval_ckpt.py \
        --ckpt models/esp32_helix_v1.pt \
        --data dataset/train_esp32.csv \
        --encoded-cache dataset/encoded_cache

注意：val 集是 seed=0 的 5% 随机划分，与训练进程内部的随机划分统计等价
（训练端未固定 RNG，两次划分本就不相同）。
"""
import os
import sys
import glob
import pickle
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nucleus.text import backend as B
from nucleus.text.helix import HelixLM
from train import load_vocab_file, encode_samples, load_data, build_vocab_from_data, collate, PAD


def main():
    p = argparse.ArgumentParser(description="评估 checkpoint 的 val loss")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--encoded-cache", default="", help="编码缓存目录（跳过重复编码，秒级）")
    p.add_argument("--vocab", type=int, default=2200)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    ckpt = B.torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab_size = ckpt["vocab_size"]
    max_seq = ckpt.get("max_seq", 96)

    # 词表：优先复用 ckpt 同款词表文件
    vocab_path = args.ckpt + ".vocab.json"
    vocab = load_vocab_file(vocab_path) if os.path.exists(vocab_path) else \
        build_vocab_from_data(args.data, max_vocab=args.vocab)

    # 样本：优先编码缓存，否则现场编码（慢，且与训练端词表指纹需一致）
    samples = None
    if args.encoded_cache:
        for cp in sorted(glob.glob(os.path.join(args.encoded_cache, "encoded_*.pkl")), reverse=True):
            try:
                with open(cp, "rb") as f:
                    cand = pickle.load(f)
                if cand and len(cand[0][0]) <= max_seq + 2:
                    samples = cand
                    print(f"[eval] 命中编码缓存 {os.path.basename(cp)}")
                    break
            except Exception:
                continue
    if samples is None:
        data = load_data(args.data)
        samples = encode_samples(data, vocab, vocab_size, max_seq)
    n = len(samples)

    device = B.select_device(prefer_gpu=not args.cpu)
    model = HelixLM.from_checkpoint(args.ckpt, device=device)
    model.eval()

    B.torch.manual_seed(0)
    idx = B.torch.randperm(n).tolist()
    n_val = int(n * args.val_split)
    val_samples = [samples[i] for i in idx[:n_val]]
    x_all, m_all = collate(val_samples, max_seq, PAD)
    x_all, m_all = x_all.to(device), m_all.to(device)

    loss_fn = B.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)
    total, cnt = 0.0, 0
    with B.torch.no_grad():
        for i in range(0, n_val, args.batch):
            xb, mb = x_all[i:i + args.batch], m_all[i:i + args.batch]
            bx, by, bm = xb[:, :-1], xb[:, 1:], mb[:, 1:]
            logits = model(bx)
            flat = logits.reshape(-1, vocab_size)
            ft, fm = by.reshape(-1), bm.reshape(-1)
            if fm.sum() == 0:
                continue
            loss = loss_fn(flat[fm], ft[fm])
            total += loss.item() * fm.sum().item()
            cnt += fm.sum().item()

    print(f"[eval] ckpt={os.path.basename(args.ckpt)}  样本 {n} 条  val 集 {n_val} 条")
    print(f"[eval] val loss = {total / max(cnt, 1):.4f}")


if __name__ == "__main__":
    main()
