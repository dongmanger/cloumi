"""Wave Flow Matching 生视频训练入口。

在已训好的 Wave 重建 tokenizer 的 latent 空间训练一个「速度场」网络：
真实视频 x -> z1 = Wave.encode(x)，采样 z0 ~ N(0,I)、t ~ U[0,1]，
z_t = (1-t)z0 + t z1，网络预测 v = z1 - z0，MSE 训练。
采样时从噪声沿 v 做 Euler 积分到 z1，再 Wave.decode(z1) 生成视频。

数据复用 train_wave.py 的帧序列 / synthetic 两种来源。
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
from torch.utils.data import DataLoader

from nucleus.text import backend as B
from nucleus.video import NucleusWave, WaveFlowMatcher
from train_wave import load_video_dirs, VideoDataset


def save_gif(video, path, scale=5, duration=200):
    """video: [C,T,H,W] numpy [0,1] -> gif（放大 scale 倍）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    T = video.shape[1]
    frames = []
    for t in range(T):
        fr = video[:, t].transpose(1, 2, 0)          # [H,W,C]
        fr = (np.clip(fr, 0, 1) * 255).astype(np.uint8)
        fr = np.repeat(np.repeat(fr, scale, axis=0), scale, axis=1)
        frames.append(Image.fromarray(fr))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0)


@torch.no_grad()
def sample_video(flow, wave, z_mean, z_std, n_steps, device, seed=0):
    """从噪声采样生成视频（归一化 latent 空间）。"""
    torch.manual_seed(seed)
    z = torch.randn(1, wave.n_tokens, flow.dim, device=device)  # 归一化空间噪声
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.tensor([i * dt], device=device)
        v = flow(z, t)
        z = z + v * dt
    z1 = z * z_std + z_mean                        # 反归一化
    return wave.decode(z1)[0].cpu().numpy()        # [C,T,H,W]


def sample_time(b, device):
    """logit-normal 时间采样：t = sigmoid(N(0,1))。

    均匀采样会在 t≈0/1 两端浪费大量训练量（那里 z_t 几乎全由噪声/真实 latent 决定，
    信息量低）。logit-normal 让训练集中在中间时刻，显著缓解生成 latent 的方差坍缩。
    """
    return torch.sigmoid(torch.randn(b, device=device))


def main():
    p = argparse.ArgumentParser(description="Wave Flow Matching 生视频训练")
    p.add_argument("--data", default="", help="视频帧序列目录")
    p.add_argument("--synthetic", action="store_true", help="用随机噪声视频（诊断）")
    p.add_argument("--init", required=True, help="已训好的 Wave tokenizer checkpoint")
    p.add_argument("--save", default="wave_flow.pt", help="保存 flow checkpoint 路径")
    # 架构（与 tokenizer 一致）
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--t-patch", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--flow-depth", type=int, default=12, help="flow 网络层数")
    p.add_argument("--time-dim", type=int, default=128)
    # 训练
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-steps", type=int, default=64, help="采样 Euler 步数")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=8, help="数据加载进程数")
    args = p.parse_args()

    if not args.synthetic and not args.data:
        p.error("需要 --data 或 --synthetic")

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"Wave Flow Matching 训练  设备={device}  后端={B.backend_name}")
    print("=" * 60)

    # ---- 数据 ----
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
    nw = args.num_workers
    val_loader = (DataLoader(VideoDataset(val_dirs, **ds_kwargs),
                             batch_size=args.batch, shuffle=False, num_workers=nw)
                  if val_dirs else None)

    # ---- tokenizer（冻结）----
    wave = NucleusWave(num_frames=args.num_frames, img_size=args.img_size,
                       t_patch=args.t_patch, patch_size=args.patch_size,
                       dim=args.dim, depth=args.depth, d_state=args.d_state).to(device)
    ck = torch.load(args.init, map_location="cpu")
    missing, unexpected = wave.load_state_dict(ck["state_dict"], strict=False)
    print(f"[tokenizer] 加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")
    for prm in wave.parameters():
        prm.requires_grad_(False)
    wave.eval()

    # ---- latent 统计（归一化，让 z1 接近 N(0,1)）+ 一次性预计算缓存 ----
    # tokenizer 冻结，latent 是确定性的：这里读一遍视频 encode 后缓存，
    # 后续训练/验证直接取 latent，不再重复「读帧 + encode」，大幅提速。
    stat_loader = DataLoader(VideoDataset(train_dirs, **ds_kwargs),
                             batch_size=args.batch, shuffle=False, num_workers=nw)
    print("[统计] 计算 latent mean/std 并缓存 ...")
    zs = []
    raw_train = []                                      # 缓存未归一化 latent [B,N,dim]
    with torch.no_grad():
        for x in stat_loader:
            x = x.permute(0, 2, 1, 3, 4).to(device)      # [B,C,T,H,W]
            z = wave.encode(x)                            # [B,N,dim]
            raw_train.append(z.cpu())
            zs.append(z.flatten(0, 1))
    zs = torch.cat(zs, dim=0)                             # [M, dim]
    z_mean = zs.mean(0).to(device)                        # [dim]
    z_std = zs.std(0).clamp_min(1e-4).to(device)          # [dim]
    del zs
    print(f"[统计] latent mean={z_mean.mean().item():.3f} std={z_std.mean().item():.3f}")

    # ---- 归一化缓存 ----
    train_z = torch.cat(raw_train, dim=0)                 # [n_train,N,dim] CPU
    train_z = (train_z - z_mean.cpu()) / z_std.cpu()
    del raw_train
    n_train = train_z.size(0)

    val_z = None
    if val_loader is not None:
        raw_val = []
        with torch.no_grad():
            for x in val_loader:
                x = x.permute(0, 2, 1, 3, 4).to(device)
                raw_val.append(wave.encode(x).cpu())
        val_z = torch.cat(raw_val, dim=0)
        val_z = (val_z - z_mean.cpu()) / z_std.cpu()
        del raw_val
    print(f"[缓存] train latent {tuple(train_z.shape)}  val latent {tuple(val_z.shape) if val_z is not None else None}")

    # ---- flow matcher ----
    flow = WaveFlowMatcher(dim=args.dim, depth=args.flow_depth,
                           d_state=args.d_state, time_dim=args.time_dim).to(device)
    n_params = sum(p.numel() for p in flow.parameters())
    print(f"[模型] FlowMatcher 参数 {n_params:,}（depth={args.flow_depth} time_dim={args.time_dim}）")

    opt = B.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=1e-4,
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
        flow.eval()
        total, cnt = 0.0, 0
        for i in range(0, val_z.size(0), args.batch):
            z1 = val_z[i:i + args.batch].to(device)
            z0 = torch.randn_like(z1)
            t = sample_time(z1.size(0), device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t)
            total += loss_fn(v, z1 - z0).item() * z1.size(0)
            cnt += z1.size(0)
        flow.train()
        return total / max(cnt, 1)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(args.epochs):
        flow.train()
        total, cnt = 0.0, 0
        perm = torch.randperm(n_train)
        for i in range(0, n_train, args.batch):
            z1 = train_z[perm[i:i + args.batch]].to(device)   # 归一化 latent
            z0 = torch.randn_like(z1)
            t = sample_time(z1.size(0), device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t)                              # [B,N,dim] 速度场
            loss = loss_fn(v, z1 - z0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            B.torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total += loss.item() * z1.size(0)
            cnt += z1.size(0)

        avg_train = total / max(cnt, 1)
        val_loss = evaluate() if val_z is not None else avg_train
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  train={avg_train:.4f}  "
              f"val={val_loss:.4f}  best={best_val:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

        # 每 epoch 采样一张 gif 观察生成质量
        vid = sample_video(flow, wave, z_mean, z_std, args.n_steps, device, seed=0)
        gif_path = args.save.replace(".pt", f"_ep{epoch + 1}.gif")
        save_gif(vid, gif_path)

    if best_state is not None:
        flow.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        torch.save({
            "backbone": "wave_flow",
            "num_frames": args.num_frames, "img_size": args.img_size,
            "t_patch": args.t_patch, "patch_size": args.patch_size,
            "dim": args.dim, "flow_depth": args.flow_depth,
            "d_state": args.d_state, "time_dim": args.time_dim,
            "z_mean": z_mean.cpu(), "z_std": z_std.cpu(),
            "state_dict": best_state,
        }, args.save)
        print(f"[保存] 最佳 FlowMatcher -> {args.save}（val={best_val:.4f}）")

        # 最终采样几张不同 seed 供查看
        for seed in [0, 1, 2]:
            vid = sample_video(flow, wave, z_mean, z_std, args.n_steps, device, seed=seed)
            save_gif(vid, args.save.replace(".pt", f"_final{seed}.gif"))
        print("[采样] 已生成最终样例 gif")


if __name__ == "__main__":
    main()
