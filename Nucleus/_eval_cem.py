"""CEM 规划验证：世界模型 + CEM 能否规划动作序列导航到目标位置。

方法：合成动力学（2D 带惯性质点）里，给定 context（T 帧观测 + T-1 步历史动作），
随机选一个目标位置，用 CEMPlanner 在 latent 空间规划 S 步动作，然后在真实环境执行，
比较「CEM 规划动作」vs「随机动作」的最终位置误差。

判据：CEM 规划的平均到达误差应显著低于随机动作（说明世界模型的 latent 动力学 + CEM
能真正导航，而非瞎猜）。

运行（项目根 g:\\Cloumi）：
    py -3 Nucleus/_eval_cem.py world_dynamics_c4.pt --n 30
"""
import argparse
import math

import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D
from nucleus.world.planner import CEMPlanner


def build_context(env, model, T):
    """采样 context：reset 后走 T-1 步，得到 T 帧观测 + T-1 步历史动作。

    返回 (ctx_obs [T,C,H,W], ctx_act [T-1,A])，当前状态停在 x_{T-1}。
    """
    env.reset()
    obs = [env.render(env.x)]
    acts = []
    for _ in range(T - 1):
        a = env.sample_action()
        _, o_next = env.step(a)
        obs.append(o_next)
        acts.append(a)
    return torch.stack(obs), torch.stack(acts)


def rollout_in_env(env, action_seq):
    """在真实环境里执行动作序列，返回最终位置。"""
    for a in action_seq:
        env.x, _ = env.step(a)
    return env.x.clone()


def main():
    p = argparse.ArgumentParser(description="CEM 规划验证")
    p.add_argument("ckpt", help="world checkpoint")
    p.add_argument("--n", type=int, default=30, help="评估场景数")
    p.add_argument("--horizon", type=int, default=5, help="规划步数 S")
    p.add_argument("--dist", type=float, default=8.0, help="目标离起点距离")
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
    A = ckpt["action_dim"]
    planner = CEMPlanner(horizon=args.horizon, action_dim=A,
                         action_scale=env.accel_scale, population=64, elites=16, iters=5)

    cem_errs, rand_errs = [], []
    with torch.no_grad():
        for _ in range(args.n):
            ctx_obs, ctx_act = build_context(env, model, T)
            start = env.x.clone()  # x_{T-1}

            # 随机目标位置（离起点 dist 像素，避开边界）
            ang = torch.rand(1) * 2 * math.pi
            goal = start + torch.tensor([math.cos(ang), math.sin(ang)]) * args.dist
            goal = goal.clamp(1.0, env.size - 1.0)
            goal_obs = env.render(goal)

            # CEM 规划
            action_seq = planner.plan(model, ctx_obs, ctx_act, goal_obs)  # [S, A]

            # 真实环境执行 CEM 规划动作
            env.x = start.clone()
            end_cem = rollout_in_env(env, action_seq)
            cem_errs.append(((end_cem - goal) ** 2).sum().sqrt().item())

            # 随机动作 baseline（同样 horizon）
            env.x = start.clone()
            rand_seq = torch.randn(args.horizon, A) * env.accel_scale
            end_rand = rollout_in_env(env, rand_seq)
            rand_errs.append(((end_rand - goal) ** 2).sum().sqrt().item())

    mc = sum(cem_errs) / len(cem_errs)
    mr = sum(rand_errs) / len(rand_errs)
    print("=" * 60)
    print(f"CEM 规划验证（{args.n} 个场景，horizon={args.horizon}，目标距离={args.dist}）")
    print("=" * 60)
    print(f"平均到达误差  CEM 规划 = {mc:.3f} px")
    print(f"平均到达误差  随机动作 = {mr:.3f} px   （CEM/随机 = {mc/mr:.3f}）")
    if mc < mr:
        print(f"[结论] CEM 规划优于随机动作：世界模型 latent 动力学 + CEM 能导航。")
    else:
        print(f"[结论] CEM 规划未优于随机动作：需排查 rollout / get_cost / CEM。")


if __name__ == "__main__":
    main()
