"""NucleusPhoton（光子）连续 token 生图自编码训练入口。

图像 → PatchEncoder → N 层双向 SSM → PatchDecoder → 重建，MSE 闭环。
本阶段训练「连续 tokenizer」（去 VAE / 去 VQ，回自回归），后续在其上接
自回归生成头 + flow matching（去噪）即可完成真正的 text-to-image。

数据：任意图片目录（递归 *.jpg/*.jpeg/*.png/*.bmp），无需标注。
运行（在项目根 g:\\Cloumi 下）：
    python Nucleus/train_photon.py --data dataset/vlm_images --epochs 50
"""
import os
import sys
import glob
import time
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from nucleus.text import backend as B
from nucleus.image import NucleusPhoton


def load_image_paths(path):
    """收集图片路径：单个文件或目录（递归）。"""
    if os.path.isfile(path):
        return [path]
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(path, "**", ext), recursive=True)
    return sorted(set(paths))


def image_transform(img_size):
    """PIL 双线性缩放 + /255 归一 -> [0,1] 的 [C,H,W] tensor（与 decoder sigmoid 对齐）。"""

    def _t(img):
        img = img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t  # [0,1]，与 PatchDecoder 的 sigmoid 输出范围一致

    return _t


class ImageDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


def main():
    p = argparse.ArgumentParser(description="NucleusPhoton 连续 token 生图自编码训练")
    p.add_argument("--data", required=True, help="图片目录或单个图片文件")
    p.add_argument("--save", default="photon.pt", help="保存 checkpoint 路径")
    p.add_argument("--init", default="", help="从已有 checkpoint 续训")
    # 架构
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.0)
    # 训练
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 张（诊断）")
    p.add_argument("--val-split", type=float, default=0.1)
    args = p.parse_args()

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"NucleusPhoton 生图自编码训练  设备={device}  后端={B.backend_name}")
    print("=" * 60)

    paths = load_image_paths(args.data)
    if args.limit > 0:
        paths = paths[: args.limit]
    print(f"[数据] {len(paths)} 张图片")

    n = len(paths)
    n_val = int(n * args.val_split) if 0 < args.val_split < 1 else 0
    perm = torch.randperm(n).tolist()
    val_paths = [paths[i] for i in perm[:n_val]]
    train_paths = [paths[i] for i in perm[n_val:]]
    print(f"[划分] train={len(train_paths)}  val={len(val_paths)}")

    transform = image_transform(args.img_size)
    train_loader = DataLoader(ImageDataset(train_paths, transform),
                              batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = (DataLoader(ImageDataset(val_paths, transform),
                             batch_size=args.batch, shuffle=False, num_workers=0)
                  if val_paths else None)

    model = NucleusPhoton(img_size=args.img_size, patch_size=args.patch_size,
                          dim=args.dim, depth=args.depth, d_state=args.d_state,
                          dropout=args.dropout).to(device)

    if args.init:
        ckpt = torch.load(args.init, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[续训] 已加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] Photon 总参数 {n_params:,}（img_size={args.img_size} "
          f"patch={args.patch_size} dim={args.dim} depth={args.depth}）")

    opt = B.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4,
                        betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()

    steps_per_epoch = max(1, len(train_paths) // args.batch)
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
        model.eval()
        total, cnt = 0.0, 0
        for x in val_loader:
            x = x.to(device)
            total += loss_fn(model(x), x).item() * x.size(0)
            cnt += x.size(0)
        model.train()
        return total / max(cnt, 1)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        total, cnt = 0.0, 0
        for x in train_loader:
            x = x.to(device)
            recon = model(x)
            loss = loss_fn(recon, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            B.torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total += loss.item() * x.size(0)
            cnt += x.size(0)

        avg_train = total / max(cnt, 1)
        val_loss = evaluate() if val_loader is not None else avg_train
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  train={avg_train:.4f}  "
              f"val={val_loss:.4f}  best={best_val:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        ckpt = {
            "backbone": "photon",
            "img_size": args.img_size, "patch_size": args.patch_size,
            "dim": args.dim, "depth": args.depth, "d_state": args.d_state,
            "state_dict": best_state,
        }
        torch.save(ckpt, args.save)
        print(f"[保存] 最佳模型 -> {args.save}（val={best_val:.4f}）")
    else:
        print("[保存] 无有效样本，未保存 checkpoint")


if __name__ == "__main__":
    main()
