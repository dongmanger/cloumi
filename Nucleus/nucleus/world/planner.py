"""CEM 规划器（自实现）：用 NucleusWorld 在 latent 空间滚动预测，规划动作序列。

复用 LeWM 的 rollout 语义（history=3 滑动窗口自回归滚动 latent，最后一步 MSE 到
goal embedding），CEM 本体自实现（不依赖 stable-worldmodel 仓库）。

原理（交叉熵方法 Cross-Entropy Method）：
    维护动作序列的高斯分布 N(mean, std)，每轮采样 population 条动作序列 → 用世界
    模型 rollout 预测最终 latent → 算到 goal latent 的距离作为 cost → 取 cost 最低的
    elites 条 → 用它们重估 (mean, std) → 下一轮。迭代 iters 轮后返回 mean。
"""
import torch

from ..text import backend as B


class CEMPlanner:
    """交叉熵方法（CEM）规划器：在 latent 空间优化动作序列。"""

    def __init__(self, horizon, action_dim, action_scale,
                 population=64, elites=16, iters=5, sigma=None):
        self.horizon = horizon
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.population = population
        self.elites = elites
        self.iters = iters
        # 初始探索 std 取 action_scale（与动作量级一致），可用 sigma 覆盖
        self.sigma = action_scale if sigma is None else sigma

    def plan(self, world, ctx_obs, ctx_act, goal_obs):
        """规划一条动作序列，使世界模型预测的最终 latent 接近 goal latent。

        ctx_obs:  [T, C, H, W] context 观测（T 帧）
        ctx_act:  [T-1, A] 历史动作（a_i 是 x_i→x_{i+1} 的动作）
        goal_obs: [C, H, W] 目标观测
        返回: [horizon, A] 最优动作序列
        """
        device = ctx_obs.device
        z_goal = world.encode(goal_obs.unsqueeze(0))       # [1, embed]

        mean = torch.zeros(self.horizon, self.action_dim, device=device)
        std = torch.full((self.horizon, self.action_dim), self.sigma, device=device)

        for _ in range(self.iters):
            acts = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(
                self.population, self.horizon, self.action_dim, device=device)
            # 把 context 广播到 population 份，一起 rollout
            B_ = self.population
            ctx_o = ctx_obs.unsqueeze(0).expand(B_, -1, -1, -1, -1)   # [B, T, C, H, W]
            ctx_a = ctx_act.unsqueeze(0).expand(B_, -1, -1)           # [B, T-1, A]
            z_final = world.rollout(ctx_o, ctx_a, acts)               # [B, embed]
            costs = ((z_final - z_goal) ** 2).sum(dim=-1)             # [B] 平方距离
            _, idx = costs.topk(self.elites, largest=False)           # 最低 cost 的 elite
            elite = acts[idx]                                         # [elites, horizon, A]
            mean = elite.mean(dim=0)
            std = elite.std(dim=0) + 1e-6

        return mean


def get_cost(world, ctx_obs, ctx_act, action_seq, goal_obs):
    """给定动作序列，返回预测最终 latent 到 goal latent 的平方距离（单条）。"""
    z_final = world.rollout(ctx_obs.unsqueeze(0), ctx_act.unsqueeze(0),
                            action_seq.unsqueeze(0))                  # [1, embed]
    z_goal = world.encode(goal_obs.unsqueeze(0))                      # [1, embed]
    return ((z_final - z_goal) ** 2).sum(dim=-1).item()
