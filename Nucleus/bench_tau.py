"""τScope 基准（bench_tau.py）：测 τ_token + 搬运字节分解 + 关键路径。

用法（在 g:\\Cloumi 下）：
    /opt/rocm-env/bin/python Nucleus/bench_tau.py                          # 合成模型演示
    /opt/rocm-env/bin/python Nucleus/bench_tau.py --ckpt models/nucleus_helix_v1.pt --prompt 你好
"""
import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nucleus.text import backend as B
from nucleus.text.helix import HelixLM
from nucleus.text.vocab import ChineseVocab, ByteVocab
from nucleus.text.tau import enable_layer_timing, measure_tau_token, report

SOS = ChineseVocab.SOS_TOKEN


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


def load_helix(ckpt_path, device):
    """从 checkpoint 重建 HelixLM（超参存于 ckpt 元数据，与 train.py 的 --init 一致）。"""
    ckpt = B.torch.load(ckpt_path, map_location=device)
    m = HelixLM(ckpt["vocab_size"], ckpt["embed"], ckpt["layers"],
                ckpt["max_seq"], 0.0,
                d_state=ckpt.get("d_state", 16), n_scales=ckpt.get("n_scales", 2),
                window=ckpt.get("window", 16), n_heads=ckpt.get("n_heads", 4),
                expand=ckpt.get("expand", 1), qkv_rank=(ckpt.get("qkv_rank") or None),
                use_engram=ckpt.get("use_engram", False),
                engram_slots=ckpt.get("engram_slots", 1024),
                use_hadamard=ckpt.get("use_hadamard", False),
                shared_layers=ckpt.get("shared_layers", False),
                kv_heads=ckpt.get("kv_heads"), use_mla=ckpt.get("use_mla", False),
                kv_rank=ckpt.get("kv_rank", 0),
                use_moe=ckpt.get("use_moe", False),
                n_experts=ckpt.get("n_experts", 8),
                moe_top_k=ckpt.get("moe_top_k", 2),
                moe_ffn_mult=ckpt.get("moe_ffn_mult", 4),
                use_route_gate=ckpt.get("use_route_gate", False),
                frozen_state=ckpt.get("frozen_state", False),
                state_bits=ckpt.get("state_bits", 8),
                early_exit_layers=ckpt.get("early_exit_layers", [])).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def main():
    p = argparse.ArgumentParser(description="τScope 基准")
    p.add_argument("--ckpt", default="", help="Helix checkpoint 路径（.pt）")
    p.add_argument("--prompt", default="你好")
    p.add_argument("--samples", type=int, default=20, help="采样步数（预热 3 步后）")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = B.select_device(prefer_gpu=not args.cpu)
    if args.ckpt:
        model = load_helix(args.ckpt, device)
        vocab_path = args.ckpt + ".vocab.json"
        vocab = load_vocab(vocab_path) if os.path.exists(vocab_path) else ChineseVocab(512)
        print(f"[τScope] 模型：{args.ckpt} @ {device}")
    else:
        model = HelixLM(1024, 64, 3, 32, 0.0, d_state=16, window=16, n_heads=4).to(device).eval()
        vocab = ChineseVocab(512)
        print(f"[τScope] 合成模型（vocab=1024 embed=64 layers=3）@ {device}")

    toks = [t for t in vocab.encode(args.prompt) if 0 < t < vocab.vocab_size]
    prompt_tokens = [SOS] + toks
    enable_layer_timing(model)
    tau, _ = measure_tau_token(model, prompt_tokens, warmup=3, samples=args.samples)
    print(report(model, tau, samples=args.samples))


if __name__ == "__main__":
    main()
