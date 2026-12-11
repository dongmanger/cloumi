"""Photon Flow Matching 文生图训练入口。

在已训好的 Photon 重建 tokenizer 的 latent 空间训练一个「条件速度场」网络：
    图像 x -> z1 = Photon.encode(x)，采样 z0 ~ N(0,I)、t ~ U[0,1]，
    z_t = (1-t)z0 + t z1，网络预测 v = z1 - z0（条件 = 文本 caption 编码 c），
    MSE 训练。采样时从噪声沿 v 做 Euler 积分到 z1，再 Photon.decode(z1) 生成图。

数据复用 Prism 的中文图文对 jsonl（image/prompt/response），response 作为文生图的文本条件。
"""
import os
import sys
import json
import time
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from nucleus.text import backend as B
from nucleus.text.vocab import ChineseVocab, ByteVocab
from nucleus.image import NucleusPhoton, TextEncoder, PhotonFlowMatcher
from nucleus.image.photon_flow import encode_text, sample_image


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------

def load_pairs(path):
    """读 jsonl 图文对，返回 [(img_path, caption), ...]，caption 来自 response。"""
    pairs = []
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            img = (o.get("image") or "").strip()
            cap = (o.get("response") or "").strip()
            if not img or not cap:
                continue
            if not os.path.isabs(img):
                img = os.path.join(base, img)
            pairs.append((img, cap))
    return pairs


def image_transform(img_size):
    """PIL 双线性缩放 + /255 归一 -> [0,1] 的 [C,H,W] tensor（与 Photon decoder sigmoid 对齐）。"""

    def _t(img):
        img = img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    return _t


def preload_images(samples, transform):
    """一次性把所有图片 resize 成 [3,H,W] tensor 缓存到内存，避免每个 epoch 重复解码。"""
    imgs = []
    for img_path, _ids, _mask in samples:
        img = Image.open(img_path).convert("RGB")
        imgs.append(transform(img))          # [3, H, W]
    return torch.stack(imgs, dim=0)          # [N, 3, H, W]


class T2IDataset(Dataset):
    """预加载图片（共享 [N,3,H,W] tensor）+ 已编码文本（ids, mask），按索引切片。"""

    def __init__(self, imgs, idx_list, samples):
        self.imgs = imgs                     # [N,3,H,W] 共享 tensor（CPU）
        self.idx_list = idx_list             # 该 split 的样本索引
        self.samples = samples               # [(ids, mask), ...] 全量

    def __len__(self):
        return len(self.idx_list)

    def __getitem__(self, i):
        si = self.idx_list[i]
        ids, mask = self.samples[si]
        return self.imgs[si], torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.float)


def load_vocab_file(path):
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("type") == "byte":
        return ByteVocab.from_vocab_file(path)
    return ChineseVocab.from_vocab_file(path)


def save_image(img, path, scale=4):
    """img: [C,H,W] numpy [0,1] -> png（放大 scale 倍）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.clip(img, 0, 1).transpose(1, 2, 0) * 255.0
    arr = arr.astype(np.uint8)
    arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    Image.fromarray(arr).save(path)


def main():
    p = argparse.ArgumentParser(description="Photon Flow Matching 文生图训练")
    p.add_argument("--data", required=True, help="图文对 jsonl（image/response）")
    p.add_argument("--init", required=True, help="已训好的 Photon tokenizer checkpoint")
    p.add_argument("--vocab-file", default="", help="词表 JSON（默认从 --init 相邻 .vocab.json）")
    p.add_argument("--save", default="photon_flow.pt", help="保存 flow checkpoint 路径")
    # 架构（Photon tokenizer）
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--d-state", type=int, default=16)
    # 文本编码器
    p.add_argument("--text-depth", type=int, default=4, help="TextEncoder 层数")
    p.add_argument("--max-seq", type=int, default=96, help="文本序列长度")
    # flow 网络
    p.add_argument("--flow-depth", type=int, default=8, help="flow 网络层数")
    p.add_argument("--time-dim", type=int, default=128)
    # 训练
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-steps", type=int, default=20, help="采样 Euler 步数")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--cfg", type=float, default=0.0,
                   help="分类器无关引导强度（>0 时采样用 cond 与无条件差值外推，MVP 先不用）")
    args = p.parse_args()

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"Photon Flow Matching 文生图训练  设备={device}  后端={B.backend_name}")
    print("=" * 60)

    # ---- 词表 ----
    vocab_file = args.vocab_file or (args.init + ".vocab.json")
    if os.path.exists(vocab_file):
        vocab = load_vocab_file(vocab_file)
    else:
        vocab = ChineseVocab(512)
    vocab_size = vocab.vocab_size
    print(f"[词表] vocab_size={vocab_size}")

    # ---- 数据 ----
    pairs = load_pairs(args.data)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"[数据] {len(pairs)} 条图文对")

    samples = []
    for img_path, cap in pairs:
        ids, mask = encode_text(vocab, cap, args.max_seq)
        samples.append((img_path, ids, mask))

    n = len(samples)
    n_val = int(n * args.val_split) if 0 < args.val_split < 1 else 0
    perm = torch.randperm(n).tolist()
    train_idx = perm[n_val:]
    val_idx = perm[:n_val]
    print(f"[划分] train={len(train_idx)}  val={len(val_idx)}")

    transform = image_transform(args.img_size)
    print("[预加载] 图片 resize 到内存（一次性）...")
    imgs = preload_images(samples, transform)          # [N,3,H,W]
    print(f"[预加载] 完成，缓存 {imgs.shape[0]} 张图，形状 {tuple(imgs.shape[1:])}")

    txt_samples = [(ids, mask) for _img, ids, mask in samples]
    train_loader = DataLoader(T2IDataset(imgs, train_idx, txt_samples),
                              batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = (DataLoader(T2IDataset(imgs, val_idx, txt_samples),
                             batch_size=args.batch, shuffle=False, num_workers=0)
                  if val_idx else None)

    # ---- tokenizer（冻结）----
    photon = NucleusPhoton(img_size=args.img_size, patch_size=args.patch_size,
                           dim=args.dim, depth=args.depth, d_state=args.d_state).to(device)
    ck = torch.load(args.init, map_location="cpu")
    missing, unexpected = photon.load_state_dict(ck["state_dict"], strict=False)
    print(f"[tokenizer] 加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")
    for prm in photon.parameters():
        prm.requires_grad_(False)
    photon.eval()

    # ---- latent 统计（归一化，让 z1 接近 N(0,1)）----
    stat_loader = DataLoader(T2IDataset(imgs, train_idx, txt_samples),
                             batch_size=args.batch, shuffle=False, num_workers=0)
    print("[统计] 计算 latent mean/std ...")
    zs = []
    with torch.no_grad():
        for img, _ids, _mask in stat_loader:
            img = img.to(device)
            z = photon.encode(img)                    # [B,N,dim]
            zs.append(z.flatten(0, 1))
    zs = torch.cat(zs, dim=0)                         # [M, dim]
    z_mean = zs.mean(0).to(device)                    # [dim]
    z_std = zs.std(0).clamp_min(1e-4).to(device)      # [dim]
    print(f"[统计] latent mean={z_mean.mean().item():.3f} std={z_std.mean().item():.3f}")

    # ---- 模型 ----
    text_enc = TextEncoder(vocab_size, args.dim, args.text_depth, args.d_state).to(device)
    flow = PhotonFlowMatcher(dim=args.dim, depth=args.flow_depth,
                             d_state=args.d_state, time_dim=args.time_dim,
                             cond_dim=args.dim).to(device)
    n_params = sum(p.numel() for p in flow.parameters()) + sum(p.numel() for p in text_enc.parameters())
    print(f"[模型] TextEncoder(depth={args.text_depth}) + FlowMatcher(depth={args.flow_depth}) "
          f"参数 {n_params:,}")

    params = list(flow.parameters()) + list(text_enc.parameters())
    opt = B.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()

    steps_per_epoch = max(1, len(train_idx) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = total_steps // 20

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = B.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    @torch.no_grad()
    def evaluate():
        flow.eval()
        text_enc.eval()
        total, cnt = 0.0, 0
        for img, ids, mask in val_loader:
            img, ids, mask = img.to(device), ids.to(device), mask.to(device)
            z1 = (photon.encode(img) - z_mean) / z_std
            cond = text_enc(ids, mask)
            z0 = torch.randn_like(z1)
            t = torch.rand(z1.size(0), device=device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t, cond)
            total += loss_fn(v, z1 - z0).item() * z1.size(0)
            cnt += z1.size(0)
        flow.train()
        text_enc.train()
        return total / max(cnt, 1)

    # 采样用的固定 prompt（从 val 集抽几条 caption）
    sample_prompts = []
    for i in range(min(4, len(val_idx))):
        ids, mask = txt_samples[val_idx[i]]
        # 反解出 caption 用于展示
        sample_prompts.append(vocab.decode(ids))
    sample_prompts = sample_prompts or ["一只猫", "一座山", "一个苹果", "一辆车"]

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(args.epochs):
        flow.train()
        text_enc.train()
        total, cnt = 0.0, 0
        for img, ids, mask in train_loader:
            img, ids, mask = img.to(device), ids.to(device), mask.to(device)
            with torch.no_grad():
                z1 = (photon.encode(img) - z_mean) / z_std   # [B,N,dim] 归一化 latent
            cond = text_enc(ids, mask)                        # [B,dim]
            z0 = torch.randn_like(z1)
            t = torch.rand(z1.size(0), device=device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t, cond)                            # [B,N,dim] 速度场
            loss = loss_fn(v, z1 - z0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            B.torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            scheduler.step()
            total += loss.item() * z1.size(0)
            cnt += z1.size(0)

        avg_train = total / max(cnt, 1)
        val_loss = evaluate() if val_loader is not None else avg_train
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {
                "flow": {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()},
                "text_enc": {k: v.detach().cpu().clone() for k, v in text_enc.state_dict().items()},
            }
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  train={avg_train:.4f}  "
              f"val={val_loss:.4f}  best={best_val:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

        # 每 epoch 用固定 prompt 采样一张图观察生成质量
        for si, pr in enumerate(sample_prompts):
            img = sample_image(flow, photon, text_enc, vocab, pr, z_mean, z_std,
                               max_seq=args.max_seq, n_steps=args.n_steps,
                               device=device, seed=0)
            save_image(img, args.save.replace(".pt", f"_ep{epoch + 1}_p{si}.png"))

    if best_state is not None:
        flow.load_state_dict(best_state["flow"])
        text_enc.load_state_dict(best_state["text_enc"])
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        torch.save({
            "backbone": "photon_flow",
            "img_size": args.img_size, "patch_size": args.patch_size,
            "dim": args.dim, "depth": args.depth, "d_state": args.d_state,
            "text_depth": args.text_depth, "flow_depth": args.flow_depth,
            "time_dim": args.time_dim, "max_seq": args.max_seq,
            "vocab_size": vocab_size,
            "z_mean": z_mean.cpu(), "z_std": z_std.cpu(),
            "flow": best_state["flow"],
            "text_enc": best_state["text_enc"],
        }, args.save)
        print(f"[保存] 最佳文生图 FlowMatcher -> {args.save}（val={best_val:.4f}）")

        # 最终采样几张不同 seed 供查看
        for si, pr in enumerate(sample_prompts):
            for seed in [0, 1, 2]:
                img = sample_image(flow, photon, text_enc, vocab, pr, z_mean, z_std,
                                   max_seq=args.max_seq, n_steps=args.n_steps,
                                   device=device, seed=seed)
                save_image(img, args.save.replace(".pt", f"_final_p{si}_s{seed}.png"))
        print("[采样] 已生成最终样例图")


if __name__ == "__main__":
    main()
