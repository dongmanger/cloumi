"""决定性诊断：z1 到底可不可预测？（非线性回归上界）

背景：线性 R² 只有 0.13~0.18，但那只说明「不可**线性**预测」，不能说明「不可预测」——
render/encode 都是确定性函数，z1 = encode(render(x_{t+1})) 完全由 (历史帧, 动作) 决定。
本脚本用一个小 MLP 从 (ctx latent 展平 + 动作) 回归 z1，给出**非线性**可预测性上界：

  - 若 val MSE 远低于「预测 z1 均值」基线 → z1 可预测，flow 端到端失败是架构/训练/采样问题；
  - 若 val MSE ≈ 均值基线 → z1 含本质不可预测成分，必须改 latent 空间（VQ/瓶颈/换表示）。

同时把 MLP 预测的 z1 decode 回图像，报告重心误差（对齐端到端判据，static≈7.4px）。
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env


def centroid(img):
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    m = img[0].sum() + 1e-8
    return ((img[0] * xx[None, :]).sum() / m, (img[0] * yy[:, None]).sum() / m)


def dist(a, b):
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def make_data(photon, env, ctx_len, n, hist_action=True):
    feats, z1s = [], []
    for _ in range(n):
        env.reset()
        ctxs, acts = [], []
        for _ in range(ctx_len):
            ctxs.append(env.render(env.x))
            a_i = env.sample_action().flatten()
            acts.append(a_i)
            env.step(a_i)
        a = env.sample_action().flatten()
        _, o_true = env.step(a)
        with torch.no_grad():
            ctx_z = photon.encode(torch.stack(ctxs))          # [K, N, dim]
            z1 = photon.encode(o_true.unsqueeze(0))[0]        # [N, dim]
        feat = [ctx_z.flatten()]
        if hist_action:
            feat.append(torch.stack(acts).flatten())          # 历史动作序列（关键：提供 a_{t-1}）
        feat.append(a)
        feats.append(torch.cat(feat))
        z1s.append(z1.flatten())
    return torch.stack(feats), torch.stack(z1s)


def main():
    p = argparse.ArgumentParser(description="z1 非线性可预测性上界（MLP 回归）")
    p.add_argument("--ckpt", default="world_photon.pt")
    p.add_argument("--n-points", type=int, default=1)
    p.add_argument("--ctx-len", type=int, default=3)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--no-hist-action", action="store_true",
                   help="不使用历史动作（对照：复现 R²≈0.21 的欠定失败）")
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                           dim=ck["dim"], depth=ck["depth"], d_state=ck["d_state"],
                           bottleneck=ck.get("bottleneck", 0))
    photon.load_state_dict(ck["state_dict"], strict=False)
    photon.eval()

    env = make_env(ck["img_size"], args.n_points)
    hist_action = not args.no_hist_action
    print(f"生成 {args.samples} 个样本（ckpt={args.ckpt}, n_points={args.n_points}, "
          f"hist_action={hist_action}）...")
    X, Y = make_data(photon, env, args.ctx_len, args.samples, hist_action)
    n_val = args.samples // 5
    Xtr, Ytr, Xva, Yva = X[:-n_val], Y[:-n_val], X[-n_val:], Y[-n_val:]
    print(f"特征 {X.shape[1]} -> 目标 {Y.shape[1]}")

    # 基线：预测 z1 均值（不做任何条件）
    mean_pred = Ytr.mean(0, keepdim=True)
    mse_mean = B.F.mse_loss(mean_pred.expand_as(Yva), Yva).item()

    torch.manual_seed(0)
    net = B.nn.Sequential(
        B.nn.Linear(X.shape[1], 512), B.nn.SiLU(),
        B.nn.Linear(512, 512), B.nn.SiLU(),
        B.nn.Linear(512, Y.shape[1]),
    )
    opt = B.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = B.nn.MSELoss()
    for step in range(args.steps):
        idx = torch.randint(0, Xtr.shape[0], (args.batch,))
        loss = loss_fn(net(Xtr[idx]), Ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            with torch.no_grad():
                vm = loss_fn(net(Xva), Yva).item()
            print(f"  step {step + 1}/{args.steps}  val_mse={vm:.4f}  (均值基线 {mse_mean:.4f})", flush=True)

    with torch.no_grad():
        pred = net(Xva)
        mse_mlp = loss_fn(pred, Yva).item()
        r2 = 1 - mse_mlp / mse_mean
        # decode 预测 vs 真实，重心误差
        err = 0.0
        for i in range(Xva.shape[0]):
            img_hat = photon.decode(pred[i].view(1, photon.n_patches, -1))[0]
            img_true = photon.decode(Yva[i].view(1, photon.n_patches, -1))[0]
            err += dist(centroid(img_hat), centroid(img_true))
        err /= Xva.shape[0]

    print(f"\nMLP 回归 val MSE        = {mse_mlp:.4f}")
    print(f"均值基线 val MSE        = {mse_mean:.4f}")
    print(f"非线性可预测性 R²_mlp    = {r2:.4f}（1 - mse_mlp/mse_mean）")
    print(f"预测 z1 decode 重心误差  = {err:.2f} px（static 基线≈7.4px）")
    if r2 > 0.7:
        print("判读：z1 非线性可预测 → flow 失败是架构/训练/采样问题，不是 latent 冗余。")
    else:
        print("判读：z1 含本质不可预测成分 → 必须改 latent 空间（VQ/瓶颈）。")


if __name__ == "__main__":
    main()
