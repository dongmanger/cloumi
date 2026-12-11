"""诊断 NucleusPhoton latent 结构：验证「无正则化自编码器 latent 的冗余自由度」
是否导致 flow matching 在 t=0 处方向无法提升。

检查两项：
1. latent 能否线性还原质点位置（重心）——R² 高说明 latent 有语义结构；
2. latent 主成分谱——前几个主成分解释多少方差（若谱平坦则冗余自由度多）。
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


ck = torch.load("world_flow.pt", map_location="cpu")
photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                       dim=ck["dim"], depth=ck["tok_depth"], d_state=ck["d_state"])
photon.load_state_dict(ck["tokenizer"], strict=False)
photon.eval()

env = PointMass2D(size=ck["img_size"])
n = 300
imgs, poses = [], []
for _ in range(n):
    x = torch.rand(2) * (env.size - 1)
    imgs.append(env.render(x))
    poses.append(x)
imgs = torch.stack(imgs)                       # [n, 3, H, W]
poses = torch.stack(poses)                     # [n, 2]

with torch.no_grad():
    z = photon.encode(imgs)                    # [n, N, dim]
z_flat = z.flatten(1)                          # [n, N*dim]

# 1. 线性回归：latent -> 位置
A = torch.cat([z_flat, torch.ones(n, 1)], dim=1)
coef = torch.linalg.lstsq(A, poses).solution
pred = A @ coef
ss_res = (poses - pred).pow(2).sum()
ss_tot = (poses - poses.mean(0)).pow(2).sum()
r2 = 1 - ss_res / ss_tot
print(f"latent 线性还原位置 R² = {r2.item():.4f}（1=完全可还原，0=不可还原）")

# 2. 主成分谱
zc = z_flat - z_flat.mean(0, keepdim=True)
U, S, V = torch.svd(zc)
var = S.pow(2)
var = var / var.sum()
cum = torch.cumsum(var, 0)
for k in [1, 2, 3, 5, 10, 20, 50]:
    print(f"  前 {k:2d} 个主成分解释方差 = {cum[k-1].item():.3f}")
print(f"  总维度 = {z_flat.shape[1]}")
