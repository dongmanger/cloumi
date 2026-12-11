"""WorldFlow 世界模型生成头训练入口（POC 3：动作条件 flow matching 想象下一帧画面）。

两阶段（复用 train_photon / train_photon_fm 的模式，但数据换成合成动力学，且条件=当前帧+动作）：

  阶段 tokenizer：在线生成合成动力学帧（2D 高斯斑块），训练 NucleusPhoton 连续 token
                重建闭环（帧 -> encode -> decode -> 帧，MSE）。
  阶段 flow：冻结 tokenizer，在 latent 空间训练 WorldFlowMatcher——当前帧 latent + 动作
             -> 下一帧 latent 的速度场（flow matching），MSE(v, z1 - z0)。

运行（在项目根 g:\\Cloumi 下）：
    python Nucleus/train_world_flow.py --stage tokenizer --save world_photon.pt
    python Nucleus/train_world_flow.py --stage flow --init world_photon.pt --save world_flow.pt
"""
import os
import sys
import time
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import Dataset, DataLoader

from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env
from nucleus.world.world_flow import WorldFlowMatcher


class SynthFrames(Dataset):
    """合成动力学帧数据集：随机位置的高斯斑块帧（tokenizer 重建用）。"""

    def __init__(self, n, img_size, n_points=1):
        self.n = n
        self.env = make_env(img_size, n_points)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.env.render(self.env.random_position())     # [3, H, W]


class SynthStepPairs(Dataset):
    """合成动力学「历史帧堆叠 + 动作 -> 下一帧」三元组（flow matcher 训练用）。

    历史帧堆叠（ctx_len 帧）提供速度信息：质点带随机初始速度（惯性），单帧图像
    无法推断速度，只有多帧位移才能唯一确定下一帧，任务才可解。
    """

    def __init__(self, n, img_size, ctx_len=3, n_points=1,
                 accel_scale=4.0, vel_scale=2.0):
        self.n = n
        self.ctx_len = ctx_len
        self.env = make_env(img_size, n_points, accel_scale, vel_scale)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.env.reset()
        ctxs = []
        for _ in range(self.ctx_len):
            ctxs.append(self.env.render(self.env.x))
            self.env.step(self.env.sample_action())    # 历史帧演化（速度隐含在帧间位移）
        a = self.env.sample_action()                   # 当前动作 a_t
        _x_next, o_next = self.env.step(a)             # 下一帧 x_{t+1}
        return torch.stack(ctxs), a.flatten(), o_next  # [K,3,H,W], [2K], [3,H,W]


def encode_ctx(photon, ctx_frames, z_mean, z_std):
    """[B, K, C, H, W] 历史帧堆叠 -> [B, K*N, dim] 归一化 latent（VQ 时取量化 z_q）。"""
    B_, K, C, H, W = ctx_frames.shape
    z = photon.encode(ctx_frames.reshape(B_ * K, C, H, W))   # [B*K, N, dim]
    if photon.vq is not None:
        z = photon.vq(z)[0]                                   # 量化
    z = z.reshape(B_, K * photon.n_patches, -1)              # [B, K*N, dim]
    return (z - z_mean) / z_std


def encode_z1(photon, frame, z_mean, z_std):
    """[B, C, H, W] 下一帧图像 -> [B, N, dim] 归一化 latent（VQ 时取量化 z_q）。"""
    z = photon.encode(frame)
    if photon.vq is not None:
        z = photon.vq(z)[0]
    return (z - z_mean) / z_std


def vq_recon(model, x):
    """encode ->（VQ 量化）-> decode，返回 (recon, vq_loss)。无 VQ 时 vq_loss=0。"""
    z = model.encode(x)
    if model.vq is not None:
        z_q, vq_loss = model.vq(z)
    else:
        z_q, vq_loss = z, torch.zeros((), device=z.device)
    return model.decode(z_q), vq_loss


def lr_schedule(opt, total_steps):
    warmup_steps = total_steps // 20

    def fn(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return B.optim.lr_scheduler.LambdaLR(opt, fn)


def train_tokenizer(args):
    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"[阶段1] Photon tokenizer 重建训练  设备={device}")
    print("=" * 60)

    n_total = max(args.limit, 512)
    n_val = int(n_total * args.val_split) if 0 < args.val_split < 1 else 0
    train_ds = SynthFrames(n_total - n_val, args.img_size, args.n_points)
    val_ds = SynthFrames(n_val, args.img_size, args.n_points) if n_val else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0) if val_ds else None

    model = NucleusPhoton(img_size=args.img_size, patch_size=args.patch_size,
                          dim=args.dim, depth=args.tok_depth, d_state=args.d_state,
                          codebook_size=args.codebook_size, vq_beta=args.vq_beta,
                          bottleneck=args.bottleneck).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] Photon 参数 {n_params:,}（img={args.img_size} patch={args.patch_size} "
          f"dim={args.dim} depth={args.tok_depth} n_patches={model.n_patches} "
          f"codebook={args.codebook_size}）")

    opt = B.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()
    steps_per_epoch = max(1, len(train_ds) // args.batch)
    scheduler = lr_schedule(opt, args.tok_epochs * steps_per_epoch)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total, cnt = 0.0, 0
        for x in val_loader:
            x = x.to(device)
            recon, vq_loss = vq_recon(model, x)
            total += (loss_fn(recon, x) + vq_loss).item() * x.size(0)
            cnt += x.size(0)
        model.train()
        return total / max(cnt, 1)

    best_val, best_state = float("inf"), None
    t0 = time.time()
    for epoch in range(args.tok_epochs):
        model.train()
        total, cnt = 0.0, 0
        for x in train_loader:
            x = x.to(device)
            recon, vq_loss = vq_recon(model, x)
            loss = loss_fn(recon, x) + vq_loss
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
        print(f"epoch {epoch + 1}/{args.tok_epochs}  train={avg_train:.5f}  "
              f"val={val_loss:.5f}  best={best_val:.5f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        torch.save({
            "backbone": "photon", "img_size": args.img_size, "patch_size": args.patch_size,
            "dim": args.dim, "depth": args.tok_depth, "d_state": args.d_state,
            "codebook_size": args.codebook_size, "vq_beta": args.vq_beta,
            "bottleneck": args.bottleneck,
            "state_dict": best_state,
        }, args.save)
        print(f"[保存] tokenizer -> {args.save}（val={best_val:.5f}）")


def train_flow(args):
    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"[阶段2] WorldFlowMatcher 动作条件 flow matching 训练  设备={device}")
    print("=" * 60)

    # 冻结 tokenizer（含 VQ codebook，若 tokenizer 阶段用了 codebook_size>0）
    ck = torch.load(args.init, map_location="cpu")
    args.bottleneck = ck.get("bottleneck", args.bottleneck)   # 以 tokenizer ckpt 为准
    photon = NucleusPhoton(img_size=args.img_size, patch_size=args.patch_size,
                           dim=args.dim, depth=args.tok_depth, d_state=args.d_state,
                           codebook_size=args.codebook_size, vq_beta=args.vq_beta,
                           bottleneck=args.bottleneck).to(device)
    missing, unexpected = photon.load_state_dict(ck["state_dict"], strict=False)
    print(f"[tokenizer] 加载 {args.init}（missing={len(missing)} unexpected={len(unexpected)}）")
    for prm in photon.parameters():
        prm.requires_grad_(False)
    photon.eval()

    n_total = max(args.limit, 1024)
    n_val = int(n_total * args.val_split) if 0 < args.val_split < 1 else 0
    train_ds = SynthStepPairs(n_total - n_val, args.img_size, ctx_len=args.ctx_len,
                              n_points=args.n_points, accel_scale=args.accel_scale,
                              vel_scale=args.vel_scale)
    val_ds = SynthStepPairs(n_val, args.img_size, ctx_len=args.ctx_len,
                            n_points=args.n_points, accel_scale=args.accel_scale,
                            vel_scale=args.vel_scale) if n_val else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0) if val_ds else None

    # latent 统计（归一化，让 z1 接近 N(0,1)）
    print("[统计] 计算 latent mean/std ...")
    stat_loader = DataLoader(SynthFrames(max(args.limit, 512), args.img_size, args.n_points),
                             batch_size=args.batch, shuffle=False, num_workers=0)
    zs = []
    with torch.no_grad():
        for x in stat_loader:
            z = photon.encode(x.to(device))
            if photon.vq is not None:
                z = photon.vq(z)[0]                # 统计量化后 z_q 的分布
            zs.append(z.flatten(0, 1))
    zs = torch.cat(zs, dim=0)
    z_mean = zs.mean(0).to(device)
    z_std = zs.std(0).clamp_min(1e-4).to(device)
    print(f"[统计] latent mean={z_mean.mean().item():.3f} std={z_std.mean().item():.3f}")

    flow = WorldFlowMatcher(dim=args.dim, depth=args.flow_depth,
                            d_state=args.d_state, action_dim=args.action_dim,
                            time_dim=args.time_dim).to(device)
    n_params = sum(p.numel() for p in flow.parameters())
    print(f"[模型] WorldFlowMatcher 参数 {n_params:,}（flow_depth={args.flow_depth} "
          f"time_dim={args.time_dim}）")

    opt = B.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    loss_fn = B.nn.MSELoss()
    steps_per_epoch = max(1, len(train_ds) // args.batch)
    scheduler = lr_schedule(opt, args.flow_epochs * steps_per_epoch)

    @torch.no_grad()
    def evaluate():
        flow.eval()
        total, cnt = 0.0, 0
        for ctx, a, nxt in val_loader:
            ctx, a, nxt = ctx.to(device), a.to(device), nxt.to(device)
            z_ctx = encode_ctx(photon, ctx, z_mean, z_std)
            z1 = encode_z1(photon, nxt, z_mean, z_std)
            z0 = torch.randn_like(z1)
            t = torch.rand(z1.size(0), device=device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t, z_ctx, a)
            total += loss_fn(v, z1 - z0).item() * z1.size(0)
            cnt += z1.size(0)
        flow.train()
        return total / max(cnt, 1)

    best_val, best_state = float("inf"), None
    t0 = time.time()
    for epoch in range(args.flow_epochs):
        flow.train()
        total, cnt = 0.0, 0
        for ctx, a, nxt in train_loader:
            ctx, a, nxt = ctx.to(device), a.to(device), nxt.to(device)
            with torch.no_grad():
                z_ctx = encode_ctx(photon, ctx, z_mean, z_std)
                z1 = encode_z1(photon, nxt, z_mean, z_std)
            z0 = torch.randn_like(z1)
            t = torch.rand(z1.size(0), device=device)
            z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            v = flow(z_t, t, z_ctx, a)
            loss = loss_fn(v, z1 - z0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            B.torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total += loss.item() * z1.size(0)
            cnt += z1.size(0)
        avg_train = total / max(cnt, 1)
        val_loss = evaluate() if val_loader is not None else avg_train
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.flow_epochs}  train={avg_train:.4f}  "
              f"val={val_loss:.4f}  best={best_val:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {dt:.1f}s", flush=True)

    if best_state is not None:
        flow.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        torch.save({
            "backbone": "world_flow",
            "img_size": args.img_size, "patch_size": args.patch_size,
            "dim": args.dim, "tok_depth": args.tok_depth, "d_state": args.d_state,
            "codebook_size": args.codebook_size, "vq_beta": args.vq_beta,
            "bottleneck": args.bottleneck,
            "flow_depth": args.flow_depth, "time_dim": args.time_dim,
            "action_dim": args.action_dim, "ctx_len": args.ctx_len,
            "n_points": args.n_points,
            "accel_scale": args.accel_scale, "vel_scale": args.vel_scale,
            "z_mean": z_mean.cpu(), "z_std": z_std.cpu(),
            "flow": best_state,
            "tokenizer": {k: v.detach().cpu().clone() for k, v in photon.state_dict().items()},
        }, args.save)
        print(f"[保存] WorldFlow -> {args.save}（val={best_val:.4f}）")


def main():
    p = argparse.ArgumentParser(description="WorldFlow 世界模型生成头训练（POC 3）")
    p.add_argument("--stage", required=True, choices=["tokenizer", "flow"])
    p.add_argument("--save", default="world_flow.pt")
    p.add_argument("--init", default="", help="flow 阶段的 tokenizer checkpoint")
    # 架构
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--tok-depth", type=int, default=3)
    p.add_argument("--flow-depth", type=int, default=3)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--action-dim", type=int, default=2)
    p.add_argument("--time-dim", type=int, default=64)
    p.add_argument("--ctx-len", type=int, default=3, help="历史帧堆叠数（提供速度信息）")
    p.add_argument("--n-points", type=int, default=1,
                   help="合成环境质点数（1=单质点；>1=多质点换环境，动作维度自动=2*K）")
    p.add_argument("--accel-scale", type=float, default=1.0,
                   help="动作（加速度）幅度尺度；过大会让质点频繁撞边界截断，破坏线性动力学")
    p.add_argument("--vel-scale", type=float, default=1.0,
                   help="初始速度幅度尺度；过大会让质点频繁撞边界截断，破坏线性动力学")
    p.add_argument("--codebook-size", type=int, default=0, help="VQ codebook 大小（0=连续 token）")
    p.add_argument("--vq-beta", type=float, default=0.25, help="VQ commitment loss 权重")
    p.add_argument("--bottleneck", type=int, default=0,
                   help="信息瓶颈维度（>0 时压缩 latent 冗余自由度，修复世界模型不可预测性）")
    # 训练
    p.add_argument("--tok-epochs", type=int, default=40)
    p.add_argument("--flow-epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--val-split", type=float, default=0.1)
    args = p.parse_args()

    if args.n_points > 1:
        args.action_dim = 2 * args.n_points      # 多质点：每质点独立 2 维加速度

    if args.stage == "tokenizer":
        train_tokenizer(args)
    else:
        if not args.init:
            p.error("--stage flow 需要 --init 指定 tokenizer checkpoint")
        train_flow(args)


if __name__ == "__main__":
    main()
