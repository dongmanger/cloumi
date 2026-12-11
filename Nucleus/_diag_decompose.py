"""决定性诊断：t=0 处 flow 速度场失败，是「没抵消噪声 z0」还是「没预测目标 z1」？

flow 目标 v = z1 - z0 = (-z0) + z1。分解检查：
  cos(v_pred, -z0)：flow 是否学会「抵消输入噪声」（恒等取反，架构/残差问题）；
  cos(v_pred + z0, z1)：抵消噪声后剩余部分是否指向 z1（即「从 ctx+a 预测 z1」）。
若前者低 → 加 skip connection 让 z_t 直通输出即可修；若后者低 → 表示问题，需 VQ/降维。
"""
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

cos_vnegz0, cos_vz1, cos_resid_z1, cos_vnegz0_half = [], [], [], []
for i in range(20):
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
        for tt, tag in [(0.0, "t0"), (0.5, "t.5")]:
            t = torch.tensor([tt])
            z_t = (1 - tt) * z0 + tt * z1
            v = flow(z_t, t, z_ctx, a.unsqueeze(0))
            if tag == "t0":
                cos_vnegz0.append(float((v * (-z0)).sum() / (v.norm() * z0.norm() + 1e-8)))
                # 抵消噪声后剩余 = v + z0，应指向 z1
                resid = v + z0
                cos_resid_z1.append(float((resid * z1).sum() / (resid.norm() * z1.norm() + 1e-8)))
            else:
                cos_vnegz0_half.append(float((v * (-z0)).sum() / (v.norm() * z0.norm() + 1e-8)))

print("t=0 处：")
print(f"  cos(v, -z0) 抵消噪声      = {sum(cos_vnegz0)/len(cos_vnegz0):.3f}")
print(f"  cos(v+z0, z1) 预测目标    = {sum(cos_resid_z1)/len(cos_resid_z1):.3f}")
print(f"t=0.5 处 cos(v, -z0)        = {sum(cos_vnegz0_half)/len(cos_vnegz0_half):.3f}")
print("判读：cos(v,-z0) 高→抵消噪声OK；cos(v+z0,z1) 高→预测z1 OK。")
