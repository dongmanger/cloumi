"""NucleusWorld JEPA 世界模型训练入口（POC 2：动作条件 SSM 版）。

T 帧窗口 (o_hist, a_hist, o_next) -> z_hist, z_target -> 预测 ẑ_next，
loss = MSE(ẑ_next, z_target) + λ·SIGReg(z)（防坍缩）。

数据：
  1. 帧序列目录：--data 指向目录，每个子目录 = 一个视频帧序列（滑动窗口取 T 帧历史 +
     下一帧，动作暂用零占位，待 gym 数据生成后替换为真实动作）；
  2. --synthetic：随机噪声帧 + 随机动作（诊断/冒烟，验证训练循环 + 动作条件）。

运行（项目根 g:\\Cloumi）：
    python Nucleus/train_world.py --synthetic --limit 256 --epochs 10

监控指标：pred_loss（预测误差）、reg_loss（SIGReg）、latent_std（z 的 std，应保持
>0 且向 1 收敛，趋近 0 即表示坍缩）。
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
from nucleus.world import NucleusWorld, sigreg
from nucleus.world.synth import PointMass2D, gen_trajectory


def load_video_dirs(path):
    """收集视频帧序列目录：每个子目录（含帧图片）视为一个视频。"""
    if not os.path.isdir(path):
        return []
    dirs = []
    for name in sorted(os.listdir(path)):
        sub = os.path.join(path, name)
        if os.path.isdir(sub):
            dirs.append(sub)
    if not dirs:
        frames = sorted_frames(path)
        if frames:
            dirs = [path]
    return sorted(dirs)


def sorted_frames(video_dir):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    frames = []
    for ext in exts:
        frames += glob.glob(os.path.join(video_dir, ext))
    return sorted(frames)


def load_img(fp, img_size):
    img = Image.open(fp).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # [0,1]


class FrameSeqDataset(Dataset):
    """T 帧窗口序列 (o_hist, a_hist, o_next) 数据集。

    o_hist: [T, C, H, W] 历史帧，a_hist: [T, A] 历史动作，o_next: [C, H, W] 下一帧。
    synthetic 用随机帧 + 随机动作；真实模式从帧序列滑动窗口取，动作暂用零占位
    （待 gym 数据生成后替换）。
    """

    def __init__(self, dirs, img_size, action_dim, history, synthetic=False,
                 dynamics=False, limit=0):
        self.img_size = img_size
        self.action_dim = action_dim
        self.history = history
        self.synthetic = synthetic
        self.dynamics = dynamics
        self.env = PointMass2D(size=img_size) if dynamics else None
        self.seqs = []
        if synthetic or dynamics:
            self.n = max(limit, 64)
        else:
            for d in dirs:
                frames = sorted_frames(d)
                for i in range(len(frames) - history):
                    self.seqs.append(frames[i:i + history + 1])
            self.n = len(self.seqs)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.synthetic:
            o_hist = torch.rand(self.history, 3, self.img_size, self.img_size)
            a_hist = torch.rand(self.history, self.action_dim)
            o_next = torch.rand(3, self.img_size, self.img_size)
            return o_hist, a_hist, o_next
        if self.dynamics:
            # 动作决定位移：给定历史帧无法唯一预测下一帧，必须结合动作
            return gen_trajectory(self.env, self.history)
        fps = self.seqs[i]  # history + 1 帧
        o_hist = torch.stack([load_img(f, self.img_size) for f in fps[:self.history]])
        a_hist = torch.zeros(self.history, self.action_dim)  # 占位，待真实动作
        o_next = load_img(fps[self.history], self.img_size)
        return o_hist, a_hist, o_next


def main():
    p = argparse.ArgumentParser(description="NucleusWorld JEPA 世界模型训练（POC 2）")
    p.add_argument("--data", default="", help="视频帧序列目录")
    p.add_argument("--synthetic", action="store_true", help="用随机噪声帧 + 随机动作（诊断）")
    p.add_argument("--synth-dynamics", action="store_true",
                   help="用自研合成动力学（2D 受控质点）生成 (o,a,o')，验证动作条件因果")
    p.add_argument("--save", default="world.pt", help="保存 checkpoint 路径")
    p.add_argument("--init", default="", help="从已有 checkpoint 续训")
    # 架构
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--embed", type=int, default=192)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--action-dim", type=int, default=2, help="动作维度 A")
    p.add_argument("--history", type=int, default=3, help="历史窗口 T 帧")
    p.add_argument("--pred-depth", type=int, default=4, help="SSM predictor 层数")
    # 训练
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sigreg-lambda", type=float, default=0.09, help="SIGReg 权重 λ（统计量已乘样本数，对齐 LeWM）")
    p.add_argument("--n-proj", type=int, default=1024, help="SIGReg 投影方向数 K")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 个视频（诊断）")
    p.add_argument("--val-split", type=float, default=0.1)
    args = p.parse_args()

    if not args.synthetic and not args.synth_dynamics and not args.data:
        p.error("需要 --data（帧序列目录）、--synthetic 或 --synth-dynamics")

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"NucleusWorld JEPA 世界模型训练（POC 2）  设备={device}  后端={B.backend_name}")
    print("=" * 60)

    dirs = load_video_dirs(args.data) if args.data else []
    if args.limit > 0:
        dirs = dirs[: args.limit]

    if args.synthetic or args.synth_dynamics:
        mode = "合成动力学" if args.synth_dynamics else "synthetic"
        n_total = max(args.limit, 256)
        n_val = int(n_total * args.val_split) if 0 < args.val_split < 1 else 0
        train_ds = FrameSeqDataset([], args.img_size, args.action_dim, args.history,
                                   synthetic=args.synthetic, dynamics=args.synth_dynamics,
                                   limit=n_total - n_val)
        val_ds = FrameSeqDataset([], args.img_size, args.action_dim, args.history,
                                 synthetic=args.synthetic, dynamics=args.synth_dynamics,
                                 limit=n_val) if n_val else None
        print(f"[数据] {mode}  train={len(train_ds)}  val={n_val}")
    else:
        # 真实帧序列：先建全量窗口，再按窗口划分 train/val
        all_seqs = []
        for d in dirs:
            frames = sorted_frames(d)
            for i in range(len(frames) - args.history):
                all_seqs.append(frames[i:i + args.history + 1])
        n_total = len(all_seqs)
        n_val = int(n_total * args.val_split) if 0 < args.val_split < 1 else 0
        perm = torch.randperm(n_total).tolist()
        val_idx = set(perm[:n_val])
        train_seqs = [all_seqs[i] for i in range(n_total) if i not in val_idx]
        val_seqs = [all_seqs[i] for i in range(n_total) if i in val_idx]
        train_ds = FrameSeqDataset([], args.img_size, args.action_dim, args.history)
        train_ds.seqs = train_seqs
        train_ds.n = len(train_seqs)
        val_ds = FrameSeqDataset([], args.img_size, args.action_dim, args.history) if n_val else None
        if val_ds:
            val_ds.seqs = val_seqs
            val_ds.n = len(val_seqs)
        print(f"[数据] {len(dirs)} 个视频 -> {n_total} 个窗口序列  train={len(train_seqs)}  val={n_val}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0) if val_ds else None

    model = NucleusWorld(img_size=args.img_size, patch_size=args.patch_size, embed=args.embed,
                         depth=args.depth, d_state=args.d_state, action_dim=args.action_dim,
                         pred_depth=args.pred_depth).to(device)

    if args.init:
        ckpt = torch.load(args.init, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[续训] 已加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] World 总参数 {n_params:,}（img_size={args.img_size} patch={args.patch_size} "
          f"embed={args.embed} depth={args.depth} history={args.history} action={args.action_dim}）")

    opt = B.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()

    steps_per_epoch = max(1, len(train_ds) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = total_steps // 20

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = B.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def run_batch(o_hist, a_hist, o_next):
        z_hist, z_target, z_hat = model(o_hist, a_hist, o_next)
        pred_loss = loss_fn(z_hat, z_target)
        # SIGReg 约束所有观测 latent（历史 + 目标），防 encoder 坍缩盲区
        z_all = torch.cat([
            z_hist.reshape(-1, z_hist.shape[-1]),
            z_target.reshape(-1, z_target.shape[-1]),
        ], dim=0)
        reg_loss = sigreg(z_all, n_proj=args.n_proj)
        loss = pred_loss + args.sigreg_lambda * reg_loss
        latent_std = z_all.std().item()
        return loss, pred_loss.item(), reg_loss.item(), latent_std

    @torch.no_grad()
    def evaluate():
        model.eval()
        pl, rl, cnt = 0.0, 0.0, 0
        for o_hist, a_hist, o_next in val_loader:
            o_hist, a_hist, o_next = o_hist.to(device), a_hist.to(device), o_next.to(device)
            _, p_, r_, _ = run_batch(o_hist, a_hist, o_next)
            pl += p_ * o_hist.size(0)
            rl += r_ * o_hist.size(0)
            cnt += o_hist.size(0)
        model.train()
        return pl / max(cnt, 1), rl / max(cnt, 1)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        total, pl_sum, rl_sum, std_sum, cnt = 0.0, 0.0, 0.0, 0.0, 0
        for o_hist, a_hist, o_next in train_loader:
            o_hist, a_hist, o_next = o_hist.to(device), a_hist.to(device), o_next.to(device)
            loss, p_, r_, s_ = run_batch(o_hist, a_hist, o_next)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            B.torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total += loss.item() * o_hist.size(0)
            pl_sum += p_ * o_hist.size(0)
            rl_sum += r_ * o_hist.size(0)
            std_sum += s_ * o_hist.size(0)
            cnt += o_hist.size(0)

        avg_train = total / max(cnt, 1)
        avg_pl = pl_sum / max(cnt, 1)
        avg_rl = rl_sum / max(cnt, 1)
        avg_std = std_sum / max(cnt, 1)
        val_pl, val_rl = evaluate() if val_loader is not None else (avg_pl, avg_rl)
        # 用完整 loss（pred + λ·reg）做 early stopping：仅看 val_pred 会在 latent 坍缩
        # 初期（std→0 时 MSE 自然低）误选坍缩点，SIGReg 大才能识别「真·学懂动力学」。
        val_loss = val_pl + args.sigreg_lambda * val_rl
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  train={avg_train:.4f}  pred={avg_pl:.4f} "
              f"reg={avg_rl:.4f}  std={avg_std:.3f}  val_pred={val_pl:.4f} "
              f"val_loss={val_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        ckpt = {
            "backbone": "world",
            "img_size": args.img_size, "patch_size": args.patch_size,
            "embed": args.embed, "depth": args.depth, "d_state": args.d_state,
            "action_dim": args.action_dim, "history": args.history,
            "pred_depth": args.pred_depth,
            "state_dict": best_state,
        }
        torch.save(ckpt, args.save)
        print(f"[保存] 最佳模型 -> {args.save}（val_loss={best_val:.4f}）")
    else:
        print("[保存] 无有效样本，未保存 checkpoint")


if __name__ == "__main__":
    main()
