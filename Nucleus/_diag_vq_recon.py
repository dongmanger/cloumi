"""快速验证：VQ tokenizer 重建质量（逐通道重心误差）与 codebook 利用率。

支持单质点（--n-points 1）与多质点（--n-points 3，逐通道重心）。
- 单质点基线（world_photon_vq.pt，codebook 512）：利用率仅 24/512，VQ 重建重心误差 11.28px。
- 本脚本验证多质点环境下 VQ 是否仍有坍缩（换环境 + VQ 组合是否可行）。
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env


def centroids(img, n_points):
    """[3,H,W] -> [(cx,cy), ...]，逐通道重心（取前 min(K,3) 个通道）。"""
    H, W = img.shape[1], img.shape[2]
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    out = []
    for c in range(min(n_points, 3)):
        m = img[c].sum() + 1e-8
        out.append((float((img[c] * xx[None, :]).sum() / m),
                    float((img[c] * yy[:, None]).sum() / m)))
    return out


def mean_dist(a, b):
    d = [((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x, y in zip(a, b)]
    return sum(d) / max(len(d), 1)


def main():
    p = argparse.ArgumentParser(description="VQ tokenizer 重建/利用率诊断")
    p.add_argument("--ckpt", default="world_photon_mp_vq.pt")
    p.add_argument("--n-points", type=int, default=3)
    p.add_argument("--samples", type=int, default=200)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    m = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"], dim=ck["dim"],
                      depth=ck["depth"], d_state=ck["d_state"],
                      codebook_size=ck["codebook_size"])
    m.load_state_dict(ck["state_dict"], strict=False)
    m.eval()
    env = make_env(ck["img_size"], args.n_points)

    torch.manual_seed(0)
    errs, errs_cont, used = [], [], set()
    for _ in range(args.samples):
        img = env.render(env.random_position()).unsqueeze(0)      # [1,3,H,W]
        with torch.no_grad():
            z = m.encode(img)
            z_q, _ = m.vq(z)
            flat = z.reshape(-1, z.shape[-1])
            d = (flat.pow(2).sum(1, keepdim=True) + m.vq.codebook.pow(2).sum(1)[None, :]
                 - 2 * flat @ m.vq.codebook.t())
            used.update(d.argmin(1).tolist())
            recon = m.decode(z_q)[0]
            recon_cont = m.decode(z)[0]
        c_true = centroids(img[0], args.n_points)
        errs.append(mean_dist(centroids(recon, args.n_points), c_true))
        errs_cont.append(mean_dist(centroids(recon_cont, args.n_points), c_true))

    print(f"ckpt={args.ckpt}  n_points={args.n_points}  样本={args.samples}")
    print(f"VQ 量化重建重心误差      : {sum(errs) / len(errs):.2f} px")
    print(f"连续 latent 重建重心误差 : {sum(errs_cont) / len(errs_cont):.2f} px（对照）")
    print(f"codebook 利用率          : {len(used)}/{ck['codebook_size']}")


if __name__ == "__main__":
    main()
