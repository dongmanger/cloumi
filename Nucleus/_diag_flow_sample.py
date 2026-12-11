"""诊断：flow 采样生成的下一帧 latent 与真实 z1 的差异（定位端到端失败环节）。

对比三项，逐步定位失败发生在「latent 预测」还是「decode」：
  1. 采样 latent z_gen vs 真实 z1：逐维相关、MSE、均值/方差（判断速度场是否学对）；
  2. decode(z_gen) 重心 vs decode(z1) 重心 vs 真实位置（判断 decode 是否崩）；
  3. 「条件均值」对照：直接用 ctx 预测的最优线性估计 z_lin，看其重心是否接近真实
     （区分「flow 没学会」还是「latent 本身不可预测」）。
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env
from nucleus.world.world_flow import WorldFlowMatcher


def centroids(img, n_points):
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    out = []
    for c in range(min(n_points, 3)):
        m = img[c].sum() + 1e-8
        out.append((float((img[c] * xx[None, :]).sum() / m),
                    float((img[c] * yy[:, None]).sum() / m)))
    return out


def dist(a, b):
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="world_flow_gentle.pt")
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--n-steps", type=int, default=20)
    p.add_argument("--accel-scale", type=float, default=1.0)
    p.add_argument("--vel-scale", type=float, default=1.0)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                           dim=ck["dim"], depth=ck["tok_depth"], d_state=ck["d_state"],
                           codebook_size=ck.get("codebook_size", 0),
                           bottleneck=ck.get("bottleneck", 0))
    photon.load_state_dict(ck["tokenizer"], strict=False)
    photon.eval()
    flow = WorldFlowMatcher(dim=ck["dim"], depth=ck["flow_depth"], d_state=ck["d_state"],
                            action_dim=ck["action_dim"], time_dim=ck["time_dim"])
    flow.load_state_dict(ck["flow"], strict=False)
    flow.eval()

    z_mean, z_std = ck["z_mean"], ck["z_std"]
    n_points = int(ck.get("n_points", 1))
    ctx_len = int(ck.get("ctx_len", 3))
    env = make_env(ck["img_size"], n_points, args.accel_scale, args.vel_scale)
    N = photon.n_patches
    dim = ck["dim"]

    e_gen, e_true, e_mean, e_static = [], [], [], []
    cos_list, mse_list = [], []
    with torch.no_grad():
        for _ in range(args.scenes):
            env.reset()
            ctxs = []
            for _ in range(ctx_len):
                ctxs.append(env.render(env.x))
                env.step(env.sample_action())
            a = env.sample_action().flatten()
            x_true, o_true = env.step(a)

            ctx = photon.encode(torch.stack(ctxs))               # [K,N,dim]
            ctx = ((ctx.flatten(0, 1).unsqueeze(0) - z_mean) / z_std)  # [1,K*N,dim]
            z1 = photon.encode(o_true.unsqueeze(0))              # [1,N,dim]
            z1n = (z1 - z_mean) / z_std

            # 采样（复现 sample_next_frame 的积分，但保留 latent）
            z = torch.randn(1, N, dim)
            dt = 1.0 / args.n_steps
            for i in range(args.n_steps):
                t = torch.tensor([i * dt])
                z = z + flow(z, t, ctx, a.unsqueeze(0)) * dt
            z_gen = z                                                 # 归一化空间

            # 「条件均值」对照：训练集上 (ctx+a) 线性预测 z1 的最优估计，用当前样本近似
            # 直接用真实 z1 的 batch 均值不可得，这里用「z1 在 ctx 条件下」的近似：
            # 简单起见，取 z_lin = 归一化空间零向量（即条件均值≈0）作为对照基线
            z_lin = torch.zeros_like(z1n)

            def dec(zn):
                return photon.decode((zn * z_std + z_mean))[0]

            img_gen = dec(z_gen)
            img_true = dec(z1n)
            img_lin = dec(z_lin)

            c_true_pos = centroids(o_true, n_points)
            e_gen.append(sum(dist(g, t) for g, t in zip(centroids(img_gen, n_points), c_true_pos)) / n_points)
            e_true.append(sum(dist(g, t) for g, t in zip(centroids(img_true, n_points), c_true_pos)) / n_points)
            e_mean.append(sum(dist(g, t) for g, t in zip(centroids(img_lin, n_points), c_true_pos)) / n_points)
            c_last = centroids(ctxs[-1], n_points)
            e_static.append(sum(dist(g, t) for g, t in zip(c_last, c_true_pos)) / n_points)

            zg, zt = z_gen.flatten(), z1n.flatten()
            cos = float((zg * zt).sum() / (zg.norm() * zt.norm() + 1e-8))
            cos_list.append(cos)
            mse_list.append(float((zg - zt).pow(2).mean()))

    n = args.scenes
    print(f"ckpt={args.ckpt}  scenes={n}  n_steps={args.n_steps}")
    print(f"[latent] 采样 z_gen vs 真实 z1: cos={sum(cos_list)/n:.4f}  MSE={sum(mse_list)/n:.4f}")
    print(f"          z_gen.std={z_gen.std().item():.3f}  z1n.std={z1n.std().item():.3f}  "
          f"z_gen.mean={z_gen.mean().item():.3f}  z1n.mean={z1n.mean().item():.3f}")
    print(f"[像素] 重心误差(px):")
    print(f"  采样生成 decode(z_gen) : {sum(e_gen)/n:.2f}")
    print(f"  decode(真实 z1)        : {sum(e_true)/n:.2f}  （tokenizer 重建上界）")
    print(f"  decode(条件均值 0)     : {sum(e_mean)/n:.2f}  （只预测均值的效果）")
    print(f"  static 当前帧重心      : {sum(e_static)/n:.2f}")


if __name__ == "__main__":
    main()
