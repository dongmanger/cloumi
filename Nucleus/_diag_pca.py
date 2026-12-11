"""验证：PCA 降维能否让「下一帧 latent z1」变得可预测（修复 POC3 t=0 采样的关键判据）。

根因已定位：连续无正则化 latent 的冗余自由度让 z1 完整向量 R²≈0.16 不可预测。
本脚本验证：把 z1 投影到前 K 个主成分（位置子空间）后，R² 是否大幅回升。
若 K 很小（2~8）时 R²→0.9+，则「PCA 降维」是最小修复，可直接实现。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import PointMass2D


def centroid(img):
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    mass = img[0].sum() + 1e-8
    return (img[0] * xx[None, :]).sum() / mass, (img[0] * yy[:, None]).sum() / mass


def regress_r2(X, Y):
    n = X.shape[0]
    A = torch.cat([X, torch.ones(n, 1)], dim=1)
    coef = torch.linalg.lstsq(A, Y).solution
    pred = A @ coef
    ss_res = (Y - pred).pow(2).sum()
    ss_tot = (Y - Y.mean(0)).pow(2).sum()
    return (1 - ss_res / ss_tot).item()


ck = torch.load("world_photon.pt", map_location="cpu")
photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                       dim=ck["dim"], depth=ck["depth"], d_state=ck["d_state"])
photon.load_state_dict(ck["state_dict"], strict=False)
photon.eval()

env = PointMass2D(size=ck["img_size"])
n = 500
feats, z1s = [], []
for _ in range(n):
    env.reset()
    ctxs = []
    for _ in range(3):
        ctxs.append(env.render(env.x))
        env.step(env.sample_action())
    a = env.sample_action()
    _, o_true = env.step(a)
    cs = [centroid(f) for f in ctxs]
    feat = torch.tensor([c[0] for c in cs] + [c[1] for c in cs] + a.tolist())
    feats.append(feat)
    with torch.no_grad():
        z1 = photon.encode(o_true.unsqueeze(0))
    z1s.append(z1.flatten())

feats = torch.stack(feats)          # [n, 8]
z1s = torch.stack(z1s)              # [n, 1024]

# PCA
zc = z1s - z1s.mean(0, keepdim=True)
U, S, V = torch.svd(zc)             # V: [1024, 1024] 列=主成分方向
var = S.pow(2); var = var / var.sum()

print(f"完整 latent (1024 维) 可预测 R² = {regress_r2(feats, z1s):.4f}")
print("PCA 降维后可预测性：")
for K in [2, 4, 6, 8, 12, 16, 32]:
    P = V[:, :K]                    # [1024, K]
    z1_k = zc @ P                   # [n, K]
    r2 = regress_r2(feats, z1_k)
    # 反投影重建位置误差
    z1_recon = z1_k @ P.T + z1s.mean(0, keepdim=True)   # [n, 1024]
    recon = photon.decode(z1_recon.view(n, photon.n_patches, -1))
    cs_recon = [centroid(recon[i]) for i in range(n)]
    cs_true = [centroid(photon.decode(z1s[i].view(1, photon.n_patches, -1))[0]) for i in range(n)]
    err = sum(((cs_recon[i][0]-cs_true[i][0])**2 + (cs_recon[i][1]-cs_true[i][1])**2)**0.5
              for i in range(n)) / n
    print(f"  K={K:2d}: 可预测 R²={r2:.4f}  累计方差={var[:K].sum():.3f}  反投影重心误差={err:.2f}px")
