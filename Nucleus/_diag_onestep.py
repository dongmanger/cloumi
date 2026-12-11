"""区分实验：flow 在 t=0 的「单步预测 z1_hat」decode 后重心误差 vs 多步采样误差。

新 forward 下 v = out_proj(h) - z_t，故 t=0 时 v + z_t = out_proj(h) 就是网络对 z1 的直接
预测。若单步预测重心误差已 ~随机，说明 flow 在 t=0 就预测不出位置（表示/优化问题，
需降维/VQ）；若单步预测误差小、多步积分后才变大，则是采样积分问题（改采样器）。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import PointMass2D
from nucleus.world.world_flow import WorldFlowMatcher


def centroid(img):
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    mass = img[0].sum() + 1e-8
    cx = (img[0] * xx[None, :]).sum() / mass
    cy = (img[0] * yy[:, None]).sum() / mass
    return cx, cy


def dist(a, b):
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def encode_ctx(photon, ctx_frames, z_mean, z_std):
    B_, K, C, H, W = ctx_frames.shape
    z = photon.encode(ctx_frames.reshape(B_ * K, C, H, W))
    if photon.vq is not None:
        z = photon.vq(z)[0]
    z = z.reshape(B_, K * photon.n_patches, -1)
    return (z - z_mean) / z_std


ck = torch.load("world_flow.pt", map_location="cpu")
photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                       dim=ck["dim"], depth=ck["tok_depth"], d_state=ck["d_state"],
                       codebook_size=ck.get("codebook_size", 0))
photon.load_state_dict(ck["tokenizer"], strict=False); photon.eval()
flow = WorldFlowMatcher(dim=ck["dim"], depth=ck["flow_depth"], d_state=ck["d_state"],
                        action_dim=ck["action_dim"], time_dim=ck["time_dim"])
flow.load_state_dict(ck["flow"], strict=False); flow.eval()
z_mean, z_std = ck["z_mean"], ck["z_std"]
ctx_len = ck["ctx_len"]
env = PointMass2D(size=ck["img_size"])
N, dim = photon.n_patches, flow.dim

err_onestep, err_random, err_true = [], [], []
for i in range(60):
    env.reset()
    ctxs = []
    for _ in range(ctx_len):
        ctxs.append(env.render(env.x)); env.step(env.sample_action())
    a = env.sample_action()
    _, o_true = env.step(a)

    with torch.no_grad():
        z1 = photon.encode(o_true.unsqueeze(0))
        if photon.vq is not None:
            z1 = photon.vq(z1)[0]
        z1 = (z1 - z_mean) / z_std
        z_ctx = encode_ctx(photon, torch.stack(ctxs).unsqueeze(0), z_mean, z_std)
        z0 = torch.randn(1, N, dim)
        t = torch.tensor([0.0])
        v = flow(z0, t, z_ctx, a.unsqueeze(0))
        z1_hat = v + z0                                   # = out_proj(h)，单步预测
        z1_hat_u = z1_hat * z_std + z_mean                # 反归一化
        if photon.vq is not None:
            z1_hat_u = photon.vq(z1_hat_u)[0]             # 量化到最近 code（与采样一致）
        img_hat = photon.decode(z1_hat_u)[0]
        img_rnd = photon.decode(z0 * z_std + z_mean)[0]   # 纯噪声 z0 decode（基线）
        img_true = photon.decode(z1 * z_std + z_mean)[0]  # 真实 z1 decode（重建上界）

    c_true = centroid(o_true)
    err_onestep.append(dist(centroid(img_hat), c_true))
    err_random.append(dist(centroid(img_rnd), c_true))
    err_true.append(dist(centroid(img_true), c_true))

e1 = sum(err_onestep) / len(err_onestep)
er = sum(err_random) / len(err_random)
et = sum(err_true) / len(err_true)
print(f"t=0 单步预测 z1_hat 重心误差 : {e1:.2f} px")
print(f"纯噪声 z0 decode 重心误差    : {er:.2f} px（随机基线）")
print(f"真实 z1 decode 重建重心误差  : {et:.2f} px（tokenizer 重建上界）")
print(f"判读：单步误差≈随机 → 表示/优化问题（需降维/VQ）；单步误差小 → 采样积分问题。")
