"""诊断：量化「ctx + 动作」能否确定下一帧 latent z1（可预测性上界）。

核心判据：若 R² 高 → z1 由 ctx+a 确定，flow 采样失败是「训练/容量不足」；
若 R² 低 → z1 含大量 ctx+a 不可预测的冗余（自编码器只约束 decode、不约束 latent），
flow 采样失败是根本性的（需 VQ/降维/换信息更丰富的环境）。

对照：
  单质点环境（PointMass2D，--n-points 1）：图像信息量仅 2 维（一个位置），
  被编码进 1024 维 latent → R² 实测 ≈ 0.18（不可预测，端到端采样失败）。
  多质点环境（MultiPointMass2D，--n-points 3）：每帧 3 个独立位置（6 维）分通道渲染，
  本脚本验证 R² 是否被拉高（换环境修复是否成立）。

特征：ctx_len 帧历史逐通道重心 (ctx_len * min(K,3) * 2) + 动作 (2K)。
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env


def centroids(img, n_points):
    """[3,H,W] -> 展平的各通道重心 [min(K,3)*2]。"""
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    out = []
    for c in range(min(n_points, 3)):
        m = img[c].sum() + 1e-8
        out += [float((img[c] * xx[None, :]).sum() / m),
                float((img[c] * yy[:, None]).sum() / m)]
    return out


def regress_r2(X, Y):
    """多输出最小二乘回归的 R²（逐输出维度，特征数 << 样本数，不欠定）。"""
    n = X.shape[0]
    A = torch.cat([X, torch.ones(n, 1)], dim=1)
    coef = torch.linalg.lstsq(A, Y).solution
    pred = A @ coef
    ss_res = (Y - pred).pow(2).sum()
    ss_tot = (Y - Y.mean(0)).pow(2).sum()
    return (1 - ss_res / ss_tot).item()


def main():
    p = argparse.ArgumentParser(description="z1 可预测性诊断（单/多质点对照）")
    p.add_argument("--ckpt", default="world_photon_mp.pt")
    p.add_argument("--n-points", type=int, default=1)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--ctx-len", type=int, default=3)
    p.add_argument("--accel-scale", type=float, default=1.0)
    p.add_argument("--vel-scale", type=float, default=1.0)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                           dim=ck["dim"], depth=ck["depth"], d_state=ck["d_state"],
                           bottleneck=ck.get("bottleneck", 0))
    photon.load_state_dict(ck["state_dict"], strict=False)
    photon.eval()

    env = make_env(ck["img_size"], args.n_points, args.accel_scale, args.vel_scale)
    feats, z1s, pos_true = [], [], []
    for _ in range(args.samples):
        env.reset()
        ctxs = []
        for _ in range(args.ctx_len):
            ctxs.append(env.render(env.x))
            env.step(env.sample_action())
        a = env.sample_action().flatten()
        x_true, o_true = env.step(a)

        feat = []
        for f in ctxs:
            feat += centroids(f, args.n_points)
        feat += a.tolist()
        feats.append(torch.tensor(feat))
        pos_true.append(x_true.flatten())
        with torch.no_grad():
            z1s.append(photon.encode(o_true.unsqueeze(0)).flatten())

    feats = torch.stack(feats)
    z1s = torch.stack(z1s)
    pos_true = torch.stack(pos_true)

    r2_pos = regress_r2(feats, pos_true)
    r2_z1 = regress_r2(feats, z1s)
    print(f"ckpt={args.ckpt}  n_points={args.n_points}  样本={args.samples}")
    print(f"特征维度={feats.shape[1]}  latent 维度={z1s.shape[1]}")
    print(f"特征 -> 真实下一帧位置   R² = {r2_pos:.4f}")
    print(f"特征 -> 下一帧 latent z1 R² = {r2_z1:.4f}")
    print(f"z1 每元素方差均值 = {z1s.var(dim=0).mean().item():.3f}")
    print("对照：单质点环境同一诊断 R²≈0.18（不可预测）。")
    print(f"判读：{'换环境有效，z1 变得可预测' if r2_z1 > 0.6 else 'z1 仍不可预测，多质点不足'}")


if __name__ == "__main__":
    main()
