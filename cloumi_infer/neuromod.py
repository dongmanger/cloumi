# -*- coding: utf-8 -*-
"""NeuromodulatorBus：四维神经调质向量（DA / NE / ACh / 5-HT）。

参考实现调研结论：
- nvecoven/nmd_net（NMN 论文官方代码）里「调质」的最小算子不是新神经元，而是
  逐层的一个**乘性增益 + 加性偏置**：
      y = (W·x) * (1 + m·W_mult) + b + (m·W_bias)
  其中 m 是一小段外部信号（奖励/动作等「调质特征」）。增益矩阵零初始化 +
  偏置为 1/0 时恒等，故可以「先接上、再学」。
- tsudacode/DynaMoE（PNAS 2020 前额叶门控）的调质是**慢速门控网络**：一条
  LSTM 读上下文，输出对多个专家的选择分布，按任务级信号训练；去掉门控（lesion）
  就是专家固定不变。它说明「前额叶」= 用慢状态去做路由，而不是加深度。

本模块只取第一件事（最小、可 A/B）：把训练期已有的标量翻译成一个 4 维向量，
再乘到每个 Helix 块的残差输出上。四个维度对应四种递质：

    NE（去甲肾上腺素） 惊奇 / 警觉：即时 CE 相对长期均值的偏离（标准化）
    DA（多巴胺）       奖励预测误差：误差下降的速度（快线低于慢线 → 正向）
    ACh（乙酰胆碱）    编码 / 可塑性：NE 与 DA 的耦合（「该记下来」）
    5-HT（血清素）     稳定 / 耐心：NE 长期偏低时升高（抗遗忘、少改动）

与 Helix 现有机制的对应（本模块只实现「统一总线 + 逐层增益」，不重复实现）：
    NE  ≈ Hippocampus.surprise()（惊奇度）          —— 本模块给出在线标量
    ACh ≈ MSM 写入门控 / memory.importance          —— 可接 m[:, ACh] 调 gate
    5-HT≈ SSM 衰减（A_log）/ sleep 巩固频率          —— 尚无对应，最缺的一维
    DA  ≈ sleep 的 KD 权重 / 温度                   —— 本模块给出在线标量

设计约束：
- 不新增前向、不新增数据：输入只有 CE（训练时本来就有）；
- 零初始化：`--neuromod` 打开但未训练时，输出与关闭时逐位一致；
- 推理时若未设置调质向量（m=None），退化为恒等（等价 m=0 的基线脑状态）。
"""
import math

import torch
from torch import nn


def _sig(x):
    """数值安全的标量 sigmoid。"""
    x = max(min(float(x), 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x))


def token_novelty(h):
    """逐 token 新奇度：1 - cos(h_t, h_{t-1})，取值 [0,1]，首位置取中性 0.5。

    为什么要逐 token：全局标量只能把整条支路乘一个缓慢变化的常数，该常数可被
    输出投影的权重尺度吸收（Adam 还会归一化掉），理论上不提供新自由度。
    逐 token 的差异无法被静态权重吸收：表征突变 = 新信息，重复内容 ≈ 0。

    h: [B,L,D] -> [B,L]
    """
    hn = torch.nn.functional.normalize(h, dim=-1)
    cos = (hn[:, 1:] * hn[:, :-1]).sum(dim=-1)          # [B,L-1]
    nov = (0.5 * (1.0 - cos)).clamp(0.0, 1.0)
    return torch.nn.functional.pad(nov, (1, 0), value=0.5)


class NeuromodulatorBus:
    """训练期标量 -> 4 维调质向量 [DA, NE, ACh, 5-HT]，各维 ∈ (0,1)。"""

    ORDER = ("da", "ne", "ach", "ht")

    def __init__(self, tau_fast=0.9, tau_slow=0.995, var_decay=0.99, eps=1e-6):
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.var_decay = var_decay
        self.eps = eps
        self.ema_fast = None
        self.ema_slow = None
        self.var = 0.0
        self.da = 0.0
        self.ne = 0.5
        self.ach = 0.5
        self.ht = 0.5

    def update(self, ce):
        """用当前 batch 的 CE 更新四维状态，返回 [4] 的 float32 张量。"""
        ce = float(ce)
        if not math.isfinite(ce):
            return self.vector()
        if self.ema_slow is None:
            self.ema_fast = self.ema_slow = ce
            return self.vector()

        prev_slow = self.ema_slow
        delta = prev_slow - self.ema_fast            # >0：快线低于慢线 = 在进步
        self.ema_fast = self.tau_fast * self.ema_fast + (1 - self.tau_fast) * ce
        self.ema_slow = self.tau_slow * self.ema_slow + (1 - self.tau_slow) * ce
        self.var = (self.var_decay * self.var
                    + (1 - self.var_decay) * (ce - self.ema_slow) ** 2)
        sd = math.sqrt(self.var) + self.eps

        self.ne = _sig((ce - prev_slow) / sd)        # 惊奇：比长期预期更差
        self.da = _sig(4.0 * delta / sd)             # 奖励：误差在下降
        self.ach = 0.5 * (self.ne + self.da)         # 编码强度
        self.ht = 0.99 * self.ht + 0.01 * (1.0 - self.ne)   # 稳定 / 耐心
        return self.vector()

    def vector(self, device=None, dtype=torch.float32):
        return torch.tensor([self.da, self.ne, self.ach, self.ht],
                            device=device, dtype=dtype)

    def inspect(self):
        return {"da": round(self.da, 4), "ne": round(self.ne, 4),
                "ach": round(self.ach, 4), "ht": round(self.ht, 4),
                "ema_fast": None if self.ema_fast is None else round(self.ema_fast, 4),
                "ema_slow": None if self.ema_slow is None else round(self.ema_slow, 4)}


class NeuromodScale(nn.Module):
    """逐层调质增益（nmd_net 的增益算子 + 逐 token 新奇度）。

    y = x * (1 + m·gain) + m·bias，gain/bias 零初始化 -> 恒等。
    m 的第 2 维（ACh）会被逐 token 新奇度替换，这样调制在 token 维上有差异，
    不会被静态权重吸收。只增加 2 × n_mod × dim 参数。
    """

    def __init__(self, dim, n_mod=4):
        super().__init__()
        self.dim = dim
        self.n_mod = n_mod
        self.gain = nn.Parameter(torch.zeros(n_mod, dim))
        self.bias = nn.Parameter(torch.zeros(n_mod, dim))

    def forward(self, x, m=None, nov=None):
        """x: [B,T,D] 或 [B,D]；m: [n_mod] 或 [B,n_mod]；nov: [B,T] 或 [B]。

        m=None 时恒等返回；nov 给定时用它替换 ACh 维（逐 token）。
        """
        if m is None:
            return x
        m = m.to(device=x.device, dtype=x.dtype)
        nd = x.dim() - 1
        if m.dim() == 1:
            m = m.view(*([1] * nd), -1).expand(*x.shape[:-1], -1)
        elif m.dim() == 2 and x.dim() == 3:
            m = m.unsqueeze(1).expand(-1, x.shape[1], -1)
        if nov is not None:
            nov = nov.to(dtype=x.dtype)
            m = torch.cat([m[..., :2], nov.unsqueeze(-1), m[..., 3:]], dim=-1)
        return x * (1.0 + m @ self.gain) + m @ self.bias


if __name__ == "__main__":
    # 自检 1：误差持续下降 -> DA 高；误差突然飙升 -> NE 高、5-HT 降
    bus = NeuromodulatorBus()
    for ce in [6.0, 5.8, 5.5, 5.1, 4.6, 4.2, 3.9]:
        bus.update(ce)
    print("下降段：", bus.inspect())
    for _ in range(4):
        bus.update(9.0)
    print("飙升段：", bus.inspect())

    # 自检 2：NeuromodScale 零初始化恒等，随机 gain 后输出改变且梯度可达
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    scale = NeuromodScale(8)
    m = torch.tensor([0.8, 0.6, 0.7, 0.4])
    print("零初始化逐位一致：", torch.equal(scale(x, m), x))
    with torch.no_grad():
        scale.gain.normal_(std=0.1)
    y = scale(x, m)
    print("改动后输出改变：", not torch.equal(y, x))
    y.sum().backward()
    print("gain 梯度非零：", bool(scale.gain.grad.abs().sum() > 0))
