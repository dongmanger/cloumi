"""NucleusWave（波）时序连续 token 生视频自编码训练入口。

视频 → PatchEncoder3D → N 层双向 SSM → PatchDecoder3D → 重建，MSE 闭环。
本阶段训练「时空连续 tokenizer」，后续在其上接 text-to-video 自回归生成头
+ flow matching（去噪）。

数据（两种）：
  1. 帧序列目录：--data 指向目录，每个子目录 = 一个视频的帧序列
     （frame 按文件名升序，读前 --num-frames 帧）；
  2. --synthetic：随机噪声视频（诊断/冒烟，验证训练循环）。

运行（在项目根 g:\\Cloumi 下）：
    python Nucleus/train_wave.py --data dataset/video_frames --num-frames 8
    python Nucleus/train_wave.py --synthetic --num-frames 8 --limit 64 --epochs 5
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
from nucleus.video import NucleusWave


def load_video_dirs(path):
    """收集视频帧序列目录：每个子目录（含帧图片）视为一个视频。"""
    if not os.path.isdir(path):
        return []
    dirs = []
    for name in sorted(os.listdir(path)):
        sub = os.path.join(path, name)
        if os.path.isdir(sub):
            dirs.append(sub)
    # 若 path 本身直接含帧图片，视为单视频
    if not dirs:
        frames = sorted(glob.glob(os.path.join(path, "*.jpg")) +
                        glob.glob(os.path.join(path, "*.png")))
        if frames:
            dirs = [path]
    return sorted(dirs)


def read_frames(video_dir, num_frames, img_size):
    """读视频帧 -> [num_frames, C, H, W] tensor（[0,1]，与 decoder sigmoid 对齐）。"""
    frames = sorted(glob.glob(os.path.join(video_dir, "*.jpg")) +
                    glob.glob(os.path.join(video_dir, "*.png")) +
                    glob.glob(os.path.join(video_dir, "*.jpeg")))
    if not frames:
        return None
    out = []
    step = max(1, len(frames) // num_frames)
    picked = frames[: num_frames * step: step][:num_frames]
    # 不足 num_frames 时用最后一帧补齐
    for i in range(num_frames):
        fp = picked[i] if i < len(picked) else picked[-1]
        img = Image.open(fp).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        out.append(torch.from_numpy(arr).permute(2, 0, 1))  # [0,1]
    return torch.stack(out, dim=0)          # [T, C, H, W]


class VideoDataset(Dataset):
    def __init__(self, dirs, num_frames, img_size, synthetic=False):
        self.dirs = dirs
        self.num_frames = num_frames
        self.img_size = img_size
        self.synthetic = synthetic

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        if self.synthetic:
            return torch.rand(self.num_frames, 3, self.img_size, self.img_size)  # [0,1]
        t = read_frames(self.dirs[i], self.num_frames, self.img_size)
        if t is None:
            t = torch.rand(self.num_frames, 3, self.img_size, self.img_size)  # [0,1]
        return t


def main():
    p = argparse.ArgumentParser(description="NucleusWave 时序连续 token 生视频自编码训练")
    p.add_argument("--data", default="", help="视频帧序列目录")
    p.add_argument("--synthetic", action="store_true", help="用随机噪声视频（诊断）")
    p.add_argument("--save", default="wave.pt", help="保存 checkpoint 路径")
    p.add_argument("--init", default="", help="从已有 checkpoint 续训")
    # 架构
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--t-patch", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.0)
    # 训练
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 个视频（诊断）")
    p.add_argument("--val-split", type=float, default=0.1)
    args = p.parse_args()

    if not args.synthetic and not args.data:
        p.error("需要 --data（帧序列目录）或 --synthetic")

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"NucleusWave 生视频自编码训练  设备={device}  后端={B.backend_name}")
    print("=" * 60)

    if args.synthetic:
        n_videos = args.limit if args.limit > 0 else 64
        dirs = [f"syn_{i}" for i in range(n_videos)]
    else:
        dirs = load_video_dirs(args.data)
        if args.limit > 0:
            dirs = dirs[: args.limit]
    print(f"[数据] {len(dirs)} 个视频（synthetic={args.synthetic}）")

    n = len(dirs)
    n_val = int(n * args.val_split) if 0 < args.val_split < 1 else 0
    perm = torch.randperm(n).tolist()
    val_dirs = [dirs[i] for i in perm[:n_val]]
    train_dirs = [dirs[i] for i in perm[n_val:]]
    print(f"[划分] train={len(train_dirs)}  val={len(val_dirs)}")

    ds_kwargs = dict(num_frames=args.num_frames, img_size=args.img_size,
                     synthetic=args.synthetic)
    train_loader = DataLoader(VideoDataset(train_dirs, **ds_kwargs),
                              batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = (DataLoader(VideoDataset(val_dirs, **ds_kwargs),
                             batch_size=args.batch, shuffle=False, num_workers=0)
                  if val_dirs else None)

    model = NucleusWave(num_frames=args.num_frames, img_size=args.img_size,
                        t_patch=args.t_patch, patch_size=args.patch_size,
                        dim=args.dim, depth=args.depth, d_state=args.d_state,
                        dropout=args.dropout).to(device)

    if args.init:
        ckpt = torch.load(args.init, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[续训] 已加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] Wave 总参数 {n_params:,}（frames={args.num_frames} "
          f"img={args.img_size} t_patch={args.t_patch} patch={args.patch_size} "
          f"dim={args.dim} depth={args.depth}）")

    opt = B.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4,
                        betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()

    steps_per_epoch = max(1, len(train_dirs) // args.batch)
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
            x = x.permute(0, 2, 1, 3, 4).to(device)   # [B,T,C,H,W] -> [B,C,T,H,W]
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
            x = x.permute(0, 2, 1, 3, 4).to(device)   # [B,T,C,H,W] -> [B,C,T,H,W]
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
            "backbone": "wave",
            "num_frames": args.num_frames, "img_size": args.img_size,
            "t_patch": args.t_patch, "patch_size": args.patch_size,
            "dim": args.dim, "depth": args.depth, "d_state": args.d_state,
            "state_dict": best_state,
        }
        torch.save(ckpt, args.save)
        print(f"[保存] 最佳模型 -> {args.save}（val={best_val:.4f}）")
    else:
        print("[保存] 无有效样本，未保存 checkpoint")


if __name__ == "__main__":
    main()
