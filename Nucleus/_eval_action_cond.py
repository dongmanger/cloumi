"""动作条件有效性评估：量化 POC2 是否真正学到「动作 → 下一帧」的因果。

方法（黄金对照）：
    用训练好的 NucleusWorld，对同一批合成动力学轨迹，分别喂「真实动作 /
    零动作 / 随机动作」预测下一步 latent，比较三者 MSE。

判断依据：
    - 若动作条件被真正学到：真实动作的 pred MSE 应**显著低于**零动作和随机动作
      （因为合成动力学里动作直接决定下一帧位移，喂错动作必然预测错位置）；
    - 若模型忽略了动作（只学「位置不变」或「历史惯性」）：三者 MSE 会接近。

运行（项目根 g:\\Cloumi）：
    py -3 Nucleus/_eval_action_cond.py Nucleus/world_dynamics.pt --n 200
"""
import argparse

import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory


def main():
    p = argparse.ArgumentParser(description="动作条件有效性评估")
    p.add_argument("ckpt", help="训练好的 world checkpoint")
    p.add_argument("--n", type=int, default=200, help="评估轨迹数")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                         embed=ckpt["embed"], depth=ckpt["depth"],
                         d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                         pred_depth=ckpt["pred_depth"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    env = PointMass2D(size=ckpt["img_size"])
    T = ckpt["history"]
    loss_fn = torch.nn.MSELoss()

    cond, zero, rand = [], [], []
    with torch.no_grad():
        for _ in range(args.n):
            o_hist, a_hist, o_next = gen_trajectory(env, T)
            o_hist = o_hist.unsqueeze(0)       # [1, T, C, H, W]
            a_hist = a_hist.unsqueeze(0)       # [1, T, A]
            o_next = o_next.unsqueeze(0)       # [1, C, H, W]
            _, z_target, z_true = model(o_hist, a_hist, o_next)
            _, _, z_zero = model(o_hist, torch.zeros_like(a_hist), o_next)
            _, _, z_rand = model(o_hist, torch.randn_like(a_hist), o_next)
            cond.append(loss_fn(z_true, z_target).item())
            zero.append(loss_fn(z_zero, z_target).item())
            rand.append(loss_fn(z_rand, z_target).item())

    mc, mz, mr = (sum(x) / len(x) for x in (cond, zero, rand))
    print("=" * 60)
    print(f"动作条件有效性评估（{args.n} 条合成动力学轨迹）")
    print("=" * 60)
    print(f"pred MSE  真实动作 = {mc:.4f}")
    print(f"pred MSE  零动作   = {mz:.4f}   （真实/零 = {mc/mz:.3f}）")
    print(f"pred MSE  随机动作 = {mr:.4f}   （真实/随机 = {mc/mr:.3f}）")
    if mc < mz * 0.5 and mc < mr * 0.5:
        print(f"[结论] 动作条件已被学到：真实动作误差显著低于错误动作（≥2×）。")
    else:
        print(f"[结论] 动作条件未被充分学到：真实动作与错误动作误差接近，需排查。")


if __name__ == "__main__":
    main()
