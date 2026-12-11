"""Helix golden 参考生成：用与 C 内核完全一致的 INT8 量化权重跑 PyTorch，
导出每步 logits，用于验证 helix_inference.h 的正确性。

支持新版 Helix 结构（Q/KV 投影拆分 + GQA + RouteGate + FrozenState）。

与 C 侧对齐的量化口径（复用 export_helix.quantize_state_dict）：
  - Linear/Embedding 权重 -> INT8 * scale
  - LayerNorm weight/bias  -> int16 / 256
  - dt_proj.bias           -> int32 / 1024
  - A_log / D              -> float（不量化）

用法（在 g:\\Cloumi 下，WSL 的 rocm-env python）：
  # 1) 生成一个最小新结构测试模型（无训练，随机权重，仅验证结构/量化对齐）
  python Nucleus/gen_helix_golden.py --make-test-ckpt models/test_helix_new.pt
  # 2) 生成 golden 参考（token 序列 + 每步 logits）
  python Nucleus/gen_helix_golden.py --ckpt models/test_helix_new.pt --out-dir /tmp/helix_build
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # 使 nucleus 包与 export_helix 可导入

from nucleus.text.helix import HelixLM
import export_helix


def _dequantize_int4(packed, scale, orig_shape):
    """int4 per-channel 解包：packed [out, ceil(in/2)] uint8 + scale [out] -> [out, in] float。"""
    out, in_ = orig_shape
    flat = packed.reshape(out, -1).astype(np.int32)
    lo = (flat & 0x0F) - 8
    hi = ((flat >> 4) & 0x0F) - 8
    vals = np.stack([lo, hi], axis=-1).reshape(out, -1)[:, :in_]
    return (vals.astype(np.float32)) * scale.reshape(out, 1)


def dequantize(q, scales, sd=None, bits=8):
    """把 export_helix.quantize_state_dict 的输出反量化为 float32。"""
    dq = {}
    for k, v in q.items():
        if k in scales:
            if bits == 4:
                dq[k] = _dequantize_int4(v, scales[k], sd[k].shape)
            else:
                dq[k] = v.astype(np.float32) * scales[k]
        elif v.dtype == np.int16:
            dq[k] = v.astype(np.float32) / 256.0
        elif v.dtype == np.int32:
            dq[k] = v.astype(np.float32) / 1024.0
        else:  # float（A_log / D）
            dq[k] = v.astype(np.float32)
    return dq


def detect_meta(sd, n_heads):
    """从 state_dict 推断结构（与 export_helix.detect_structure 同源，但独立）。"""
    vocab = int(sd["tok_emb.weight"].shape[0])
    embed = int(sd["tok_emb.weight"].shape[1])
    layers = 0
    while f"layers.{layers}.in_proj.weight" in sd:
        layers += 1
    d_inner = int(sd["layers.0.in_proj.weight"].shape[0]) // 2
    d_state = (int(sd["layers.0.ssm.x_proj.weight"].shape[0]) - d_inner) // 2
    n_scales = int(sd["layers.0.ssm.A_log"].shape[0])
    head_dim = d_inner // n_heads

    if "layers.0.q_proj.weight" in sd:
        q_mode, q_rank = "proj", 0
    else:
        q_mode, q_rank = "lowrank", int(sd["layers.0.q_down.weight"].shape[0])

    kv_out = int(sd["layers.0.kv_proj.weight"].shape[0])
    kv_heads = kv_out // (2 * head_dim)

    return dict(vocab=vocab, embed=embed, layers=layers, d_inner=d_inner,
                d_state=d_state, n_scales=n_scales, head_dim=head_dim,
                q_mode=q_mode, q_rank=q_rank, kv_heads=kv_heads)


def make_test_ckpt(path, frozen_state=False):
    """构造一个最小新结构模型并保存（验证用，随机权重）。"""
    model = HelixLM(
        vocab_size=128, embed=64, num_layers=2, max_seq=32, dropout=0.0,
        d_state=8, n_scales=2, window=8, n_heads=4, expand=2, qkv_rank=32,
        use_engram=False, use_hadamard=False, use_fused=False,
        kv_heads=2, use_mla=False, kv_rank=0, use_moe=False,
        use_route_gate=True, frozen_state=frozen_state, state_bits=8,
    )
    model.eval()
    ckpt = {
        "layers": 2, "max_seq": 32, "n_heads": 4, "window": 8,
        "kv_heads": 2, "use_route_gate": True,
        "frozen_state": frozen_state, "state_bits": 8,
        "state_dict": model.state_dict(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(ckpt, path)
    # 生成一个最小词表 JSON（内容无关紧要，仅让 export 输出解码表以便 C 端编译）
    import json
    vocab = {"idx2char": {str(i): ("<s%d>" % i if i < 4 else "?") for i in range(128)}}
    with open(path + ".vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    keys = list(model.state_dict().keys())
    print(f"[测试模型] 已保存 {path} (+ .vocab.json)")
    print(f"  layers: {len(model.layers)} 参数量: "
          f"{sum(p.numel() for p in model.parameters())}")
    print(f"  关键键示例: {keys[0]}, {keys[3]}, ..., {keys[-1]}")


def main():
    p = argparse.ArgumentParser(description="Helix golden 参考生成")
    p.add_argument("--ckpt", default="")
    p.add_argument("--make-test-ckpt", default="", help="构造最小测试模型并保存到此路径后退出")
    p.add_argument("--frozen-state", action="store_true", help="--make-test-ckpt 时开启 FrozenState")
    p.add_argument("--out-dir", default=HERE)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--n-tokens", type=int, default=20, help="golden 用的 token 数")
    p.add_argument("--bits", type=int, default=8, choices=(4, 8), help="量化位数（与 export 时一致）")
    args = p.parse_args()

    if args.make_test_ckpt:
        make_test_ckpt(args.make_test_ckpt, frozen_state=args.frozen_state)
        return

    if not args.ckpt:
        raise SystemExit("需要 --ckpt 或 --make-test-ckpt")

    # ---- 加载 checkpoint ----
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    n_heads = int(ckpt.get("n_heads", args.n_heads))
    window = int(ckpt.get("window", args.window))
    meta = detect_meta(sd, n_heads)
    meta["n_heads"] = n_heads
    meta["window"] = window
    # 结构超参（优先 checkpoint 元数据，缺省从权重反推）
    meta["kv_heads"] = int(ckpt.get("kv_heads") or meta["kv_heads"])
    meta["use_route_gate"] = bool(ckpt.get("use_route_gate", False))
    meta["frozen_state"] = bool(ckpt.get("frozen_state", False))
    meta["state_bits"] = int(ckpt.get("state_bits", 8))
    meta["use_rope"] = bool(ckpt.get("use_rope", False))
    meta["rope_theta"] = float(ckpt.get("rope_theta", 10000.0))
    print(f"[模型] {meta}")

    # ---- 与 C 一致的量化 + 反量化 ----
    q, scales = export_helix.quantize_state_dict(sd, bits=args.bits)
    dq = dequantize(q, scales, sd=sd, bits=args.bits)
    print(f"[量化] {len(q)} 张量，{'INT4' if args.bits == 4 else 'INT8'} 矩阵 {len(scales)} 个")

    # ---- 重建模型（结构超参与 ckpt 一致；engram/hadamard/moe 因 C 内核不支持，固定关闭） ----
    model = HelixLM(
        vocab_size=meta["vocab"], embed=meta["embed"], num_layers=meta["layers"],
        max_seq=ckpt.get("max_seq", 96), dropout=0.0,
        d_state=meta["d_state"], n_scales=meta["n_scales"], window=meta["window"],
        n_heads=meta["n_heads"], expand=ckpt.get("expand", meta["d_inner"] // meta["embed"]),
        qkv_rank=(meta["q_rank"] if meta["q_mode"] == "lowrank" else 0),
        use_engram=False, use_hadamard=False, use_fused=False,
        kv_heads=meta["kv_heads"], use_mla=False,
        use_route_gate=meta["use_route_gate"],
        frozen_state=meta["frozen_state"], state_bits=meta["state_bits"],
        use_rope=meta["use_rope"], rope_theta=meta["rope_theta"],
    )
    state = {k: torch.from_numpy(v) for k, v in dq.items()}
    model.load_state_dict(state)
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    # ---- token 序列（无词表：固定随机整数序列，全部 < vocab） ----
    rng = np.random.RandomState(0)
    toks = [2] + [int(x) for x in rng.randint(4, meta["vocab"], size=args.n_tokens - 1)]
    print(f"[输入] {len(toks)} tokens: {toks}")

    # ---- 前向，取每个位置的 logits（logits[i] 预测 token[i+1]，与 C 一致） ----
    # 用增量 step()（串行 SSM 递归 + 滑动窗口注意力），与 helix_inference.h 的
    # 串行递归内核逐位对齐；不能用整段 forward()（其 SSM 走分块 scan，数值上
    # 与串行递归有微小差异，会被模型动力学放大）。
    with torch.no_grad():
        caches = model.create_cache(batch=1)
        rows = []
        for t in toks:
            rows.append(model.step(torch.tensor([t], dtype=torch.long), caches)[0])
        logits = torch.stack(rows, dim=0)
    logits = logits.cpu().numpy().astype(np.float32)
    print(f"[logits] {logits.shape}")

    # ---- 写文件 ----
    os.makedirs(args.out_dir, exist_ok=True)
    tokens_path = os.path.join(args.out_dir, "tokens.txt")
    bin_path = os.path.join(args.out_dir, "golden_logits.bin")
    npy_path = os.path.join(args.out_dir, "golden_logits.npy")

    with open(tokens_path, "w") as f:
        f.write(" ".join(str(t) for t in toks) + "\n")
    logits.tofile(bin_path)
    np.save(npy_path, logits)

    print(f"[写] {tokens_path}")
    print(f"[写] {bin_path} ({logits.size} floats)")
    print(f"[写] {npy_path}")


if __name__ == "__main__":
    main()
