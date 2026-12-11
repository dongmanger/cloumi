"""验证合成环境在「只给当前动作」下是否欠定（位置层面，无需 encode，排除拟合干扰）。

质点动力学：v_t = v_{t-1} + a_{t-1}，x_{t+1} = x_t + v_t + a_t + noise。
POC3 的条件是「历史帧 [x_{t-2}, x_{t-1}, x_t] + 当前动作 a_t」，但推导有：
    x_{t+1} = x_t + (x_t - x_{t-1}) + a_{t-1} + a_t
                                   ↑ 上一步动作 a_{t-1} 只给当前动作时缺失 → 任务欠定。

本脚本用线性回归对比「不给 / 给 a_{t-1}」时 x_{t+1} 的可预测 R²：
  - 若「给」≈1.0 而「不给」明显低 → 证实只给当前动作是欠定根因；
  - 若两者都 ≈1.0 → 环境无欠定，flow 失败另有原因。
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nucleus.world.synth import PointMass2D


def r2(X, Y):
    A = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    coef = torch.linalg.lstsq(A, Y).solution
    pred = A @ coef
    return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def main():
    p = argparse.ArgumentParser(description="合成环境可解性（位置层面）")
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--accel-scale", type=float, default=4.0)
    p.add_argument("--vel-scale", type=float, default=2.0)
    p.add_argument("--samples", type=int, default=3000)
    args = p.parse_args()

    torch.manual_seed(0)
    env = PointMass2D(size=args.size, accel_scale=args.accel_scale, vel_scale=args.vel_scale)
    n = args.samples
    X_no, X_yes, Y = [], [], []
    n_clamped = 0
    for _ in range(n):
        env.reset()
        cs, acts = [], []
        for _ in range(3):                       # 对齐 SynthStepPairs：3 帧历史
            cs.append(env.x.clone())
            a = env.sample_action()
            acts.append(a.clone())
            env.step(a)
        a_t = env.sample_action()                # 当前动作 a_t
        x_next, _ = env.step(a_t)                # 目标 x_{t+1}
        if x_next.min() <= 0.0 or x_next.max() >= env.size - 1.0:
            n_clamped += 1
        X_no.append(torch.cat([cs[0], cs[1], cs[2], a_t]))          # 8 维
        X_yes.append(torch.cat([cs[0], cs[1], cs[2], acts[2], a_t]))  # 10 维（含 a_{t-1}）
        Y.append(x_next.clone())

    X_no, X_yes, Y = torch.stack(X_no), torch.stack(X_yes), torch.stack(Y)
    print(f"accel_scale={args.accel_scale} vel_scale={args.vel_scale} size={args.size}")
    print(f"样本 {n}（目标撞边界 clamp 占 {n_clamped / n:.1%}）")
    print(f"只给当前动作 a_t          : R² = {r2(X_no, Y):.4f}")
    print(f"加给上一步动作 a_(t-1)    : R² = {r2(X_yes, Y):.4f}")


if __name__ == "__main__":
    main()
