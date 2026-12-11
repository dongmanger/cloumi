"""WorldFlow 采样诊断：直接在 latent 空间对比 z1_hat（采样）vs z1_true（真实下一帧 latent），
定位「生成头没学会」还是「采样/解码」出问题。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import PointMass2D
from nucleus.world.world_flow import WorldFlowMatcher


def encode_ctx(photon, ctx_frames, z_mean, z_std):
    B_, K, C, H, W = ctx_frames.shape
    z = photon.encode(ctx_frames.reshape(B_ * K, C, H, W))
    z = z.reshape(B_, K * photon.n_patches, -1)
    return (z - z_mean) / z_std


def centroid(img):
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    mass = img[0].sum() + 1e-8
    return (img[0] * xx[None, :]).sum() / mass, (img[0] * yy[:, None]).sum() / mass


ck = torch.load("world_flow.pt", map_location="cpu")
photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                       dim=ck["dim"], depth=ck["tok_depth"], d_state=ck["d_state"])
photon.load_state_dict(ck["tokenizer"], strict=False)
photon.eval()
flow = WorldFlowMatcher(dim=ck["dim"], depth=ck["flow_depth"], d_state=ck["d_state"],
                        action_dim=ck["action_dim"], time_dim=ck["time_dim"])
flow.load_state_dict(ck["flow"], strict=False)
flow.eval()
z_mean, z_std = ck["z_mean"], ck["z_std"]
ctx_len = ck["ctx_len"]

env = PointMass2D(size=ck["img_size"])
N = photon.n_patches
dim = flow.dim

latent_err, latent_norm = [], []
px_flow, px_true_delta = [], []
for i in range(20):
    env.reset()
    ctxs = []
    for _ in range(ctx_len):
        ctxs.append(env.render(env.x))
        env.step(env.sample_action())
    ctx = torch.stack(ctxs)
    a = env.sample_action()
    x_true, o_true = env.step(a)

    with torch.no_grad():
        z1_true = (photon.encode(o_true.unsqueeze(0)) - z_mean) / z_std
        z_ctx = encode_ctx(photon, ctx.unsqueeze(0), z_mean, z_std)

        # 关键检查：flow 预测的速度场 vs 真实速度场（方向 + 幅度）
        z0 = torch.randn(1, N, dim)
        for tt in [0.0, 0.05, 0.2, 0.5, 0.8, 0.95]:
            t_t = torch.tensor([tt])
            z_t = (1 - tt) * z0 + tt * z1_true
            v_pred = flow(z_t, t_t, z_ctx, a.unsqueeze(0))
            v_true = z1_true - z0
            cos = (v_pred * v_true).sum() / (v_pred.norm() * v_true.norm() + 1e-8)
            print(f"  场景{i} t={tt:.2f}: v_pred norm={v_pred.norm():.3f}  "
                  f"cos={cos:.3f}")

        # 采样（返回归一化 latent）
        z = torch.randn(1, N, dim)
        dt = 1.0 / 20
        for j in range(20):
            t = torch.tensor([j * dt])
            v = flow(z, t, z_ctx, a.unsqueeze(0))
            z = z + v * dt
        z1_hat = z

        latent_err.append((z1_hat - z1_true).pow(2).mean().item())
        latent_norm.append(z1_true.pow(2).mean().item())

        # decode 后重心
        rec_true = photon.decode(z1_true * z_std + z_mean)[0]
        rec_hat = photon.decode(z1_hat * z_std + z_mean)[0]
        c_true = centroid(rec_true)
        c_hat = centroid(rec_hat)
        px_flow.append(float(((c_hat[0]-c_true[0])**2 + (c_hat[1]-c_true[1])**2)**0.5))

print(f"latent: ||z1_hat - z1_true||² = {sum(latent_err)/len(latent_err):.4f}  "
      f"||z1_true||² = {sum(latent_norm)/len(latent_norm):.4f}")
print(f"  -> 相对误差 = {sum(latent_err)/sum(latent_norm):.3f}（<1 说明采样 latent 靠近真实）")
print(f"decode 重心误差(采样 vs 真实) = {sum(px_flow)/len(px_flow):.2f} px")
