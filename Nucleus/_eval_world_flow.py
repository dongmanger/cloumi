"""WorldFlow 生成头评估（POC 3 验证）：给定当前帧 + 动作，采样生成下一帧画面，
并用高斯斑块重心还原质点位置，量化「生成位置 vs 真实位置」的像素误差。

对比基线：
    static：直接用当前帧重心当下一帧预测（位置不变），误差 = |v + a| 必然较大；
    flow：  采样生成下一帧，重心应逼近真实下一帧位置。
    若 flow 误差显著 < static 误差，说明世界模型学会了「动作 → 下一帧」的生成。

运行（在项目根 g:\\Cloumi 下）：
    python Nucleus/_eval_world_flow.py --ckpt world_flow.pt --scenes 50
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from nucleus.text import backend as B
from nucleus.image import NucleusPhoton
from nucleus.world.synth import make_env
from nucleus.world.world_flow import WorldFlowMatcher, sample_next_frame


def centroids(img, n_points):
    """[3,H,W] tensor -> [(cx,cy), ...]，每个通道一个斑块重心（取前 min(K,3) 个通道）。

    多质点环境：质点 i 渲染到通道 i%3，故逐通道重心即各质点位置估计（K<=3 时一对一）。
    """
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


def mean_dist(a_list, b_list):
    return sum(dist(a, b) for a, b in zip(a_list, b_list)) / max(len(a_list), 1)


def main():
    p = argparse.ArgumentParser(description="WorldFlow 生成头评估（POC 3）")
    p.add_argument("--ckpt", default="world_flow.pt")
    p.add_argument("--scenes", type=int, default=50)
    p.add_argument("--n-steps", type=int, default=20)
    p.add_argument("--accel-scale", type=float, default=None, help="覆盖 ckpt 中的加速度尺度")
    p.add_argument("--vel-scale", type=float, default=None, help="覆盖 ckpt 中的初速度尺度")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = B.select_device(prefer_gpu=not args.cpu)
    print("=" * 60)
    print(f"WorldFlow 生成头评估  设备={device}")
    print("=" * 60)

    ck = torch.load(args.ckpt, map_location="cpu")
    photon = NucleusPhoton(img_size=ck["img_size"], patch_size=ck["patch_size"],
                           dim=ck["dim"], depth=ck["tok_depth"],
                           d_state=ck["d_state"],
                           codebook_size=ck.get("codebook_size", 0),
                           bottleneck=ck.get("bottleneck", 0)).to(device)
    photon.load_state_dict(ck["tokenizer"], strict=False)
    photon.eval()
    for prm in photon.parameters():
        prm.requires_grad_(False)

    flow = WorldFlowMatcher(dim=ck["dim"], depth=ck["flow_depth"],
                            d_state=ck["d_state"], action_dim=ck["action_dim"],
                            time_dim=ck["time_dim"]).to(device)
    flow.load_state_dict(ck["flow"], strict=False)
    flow.eval()

    z_mean = ck["z_mean"].to(device)
    z_std = ck["z_std"].to(device)

    n_points = int(ck.get("n_points", 1))
    accel_scale = args.accel_scale if args.accel_scale is not None else ck.get("accel_scale", 1.0)
    vel_scale = args.vel_scale if args.vel_scale is not None else ck.get("vel_scale", 1.0)
    env = make_env(ck["img_size"], n_points, accel_scale, vel_scale)
    ctx_len = int(ck.get("ctx_len", 1))
    err_flow, err_static, err_inertia = [], [], []

    for i in range(args.scenes):
        env.reset()
        ctxs = []
        for _ in range(ctx_len):
            ctxs.append(env.render(env.x))
            env.step(env.sample_action())            # 历史帧演化（速度隐含在位移中）
        ctx = torch.stack(ctxs)                      # [K, 3, H, W]
        a = env.sample_action().flatten()            # 动作 a_t（[2K]）
        x_true, o_true = env.step(a)                 # 真实下一帧 x_{t+1}

        gen = sample_next_frame(flow, photon, ctx, a, z_mean, z_std,
                                n_steps=args.n_steps, device=device,
                                seed=None)
        gen = torch.as_tensor(gen, device=device)

        c_flow = centroids(gen, n_points)
        c_true = centroids(o_true, n_points)
        c_last = centroids(ctxs[-1], n_points)                  # 当前帧（最后一帧历史）
        c_prev = centroids(ctxs[-2], n_points) if ctx_len >= 2 else c_last

        err_flow.append(mean_dist(c_flow, c_true))
        err_static.append(mean_dist(c_last, c_true))            # 位置不变
        # 惯性外推：x_t + (x_t - x_{t-1})（忽略加速度 a，纯历史外推），逐质点
        c_inertia = [(2 * l[0] - p[0], 2 * l[1] - p[1]) for l, p in zip(c_last, c_prev)]
        err_inertia.append(mean_dist(c_inertia, c_true))

    e_flow = sum(err_flow) / len(err_flow)
    e_static = sum(err_static) / len(err_static)
    e_inertia = sum(err_inertia) / len(err_inertia)
    print(f"场景数={args.scenes}  ctx_len={ctx_len}  n_steps={args.n_steps}")
    print(f"  flow    生成重心误差   : {e_flow:.2f} px")
    print(f"  static  位置不变误差   : {e_static:.2f} px")
    print(f"  inertia 惯性外推误差   : {e_inertia:.2f} px")
    print(f"  flow/static 提升 = {e_static / max(e_flow, 1e-6):.2f}x")
    print(f"  flow/inertia 提升 = {e_inertia / max(e_flow, 1e-6):.2f}x")
    print(f"  随机基线(约) = {0.5 * env.size:.2f} px（无信息时重心随机散布）")
    ok = e_flow < e_static and e_flow < e_inertia
    print(f"  结论: {'POC3 通过' if ok else 'POC3 未通过：flow 未学到动作条件'}")


if __name__ == "__main__":
    main()
