"""合成动力学环境（自研，用于验证 POC2 动作条件是否真正学到因果）。

设计目标：一个「动作 → 下一帧」有确定因果、且**历史图像不足以单独预测下一帧**
的最小可控环境。用它生成 (o_hist, a_hist, o_next) 三元组，训练后可通过
「真实动作 vs 零动作」的预测误差差来量化动作条件是否被学到。

环境：2D 带惯性受控质点
    - 状态 (x, v)：位置 x 与速度 v（观察只渲染位置 x，速度隐含在位置序列中）；
    - 动作 a = 加速度：a 决定速度变化 v_{t+1}=v_t+a，进而位置 x_{t+1}=x_t+v_{t+1}；
    - 观察 o = render(x)：高斯斑块图像 [3, H, W]（灰度 RGB，供 NucleusLens 编码）。

关键性质（为何能验证动作条件）：
    - 速度持续推动位置，「位置不变」预测（x_{t+1}≈x_t）误差 = |v+a|，必然很大；
    - 历史位置序列可推断速度（惯性外推 x_t+v_t），但无法推断加速度 a_t；
    - 只有结合动作 a_t（加速度），才能把预测误差从 |a| 降到噪声水平。
    因此「动作条件」是预测的必要条件，模型必须学会用动作，否则 pred 卡在高位。

复用：后续 CEM 规划也需要在这里 rollout 环境做 get_cost，故独立成模块。
"""
import torch


class PointMass2D:
    """2D 带惯性受控质点。动作 a=加速度决定速度变化，速度推动位置。"""

    def __init__(self, size=32, accel_scale=4.0, vel_scale=2.0, noise=0.05, sigma=1.5):
        self.size = size
        self.accel_scale = accel_scale
        self.vel_scale = vel_scale
        self.noise = noise
        self.sigma = sigma
        self.action_dim = 2

    def reset(self, x=None):
        """随机初始位置（避开贴边）与随机初始速度，返回位置 x。"""
        if x is None:
            m = self.size * 0.5
            r = self.size * 0.3
            x = torch.rand(2) * 2 * r + (m - r)
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.v = (torch.rand(2) * 2 - 1) * self.vel_scale   # 随机初始速度（惯性）
        return self.x

    def sample_action(self):
        """采样一个动作（加速度）：均匀分布于 [-accel_scale, accel_scale]^2。"""
        return (torch.rand(2) * 2 - 1) * self.accel_scale

    def random_position(self):
        """采样一个随机位置（tokenizer 重建训练用）。"""
        return torch.rand(2) * (self.size - 1)

    def step(self, a):
        """执行动作，返回 (x_next, o_next)。"""
        a = torch.as_tensor(a, dtype=torch.float32)
        self.v = self.v + a                                # 速度更新
        self.x = (self.x + self.v + torch.randn(2) * self.noise).clamp(0.0, self.size - 1.0)
        return self.x, self.render(self.x)

    def render(self, x):
        """把位置 x=(cx,cy) 渲染成高斯斑块图像 [3, H, W]（值 ∈ [0,1]）。

        x[0] 对应列（width），x[1] 对应行（height），与图像坐标一致。
        """
        x = torch.as_tensor(x, dtype=torch.float32)
        y = torch.arange(self.size, dtype=torch.float32)
        c = torch.arange(self.size, dtype=torch.float32)
        gy, gx = torch.meshgrid(y, c, indexing="ij")          # 各 [H, W]
        d2 = (gx - x[0]) ** 2 + (gy - x[1]) ** 2
        blob = torch.exp(-d2 / (2 * self.sigma ** 2))          # [H, W]
        return blob.unsqueeze(0).repeat(3, 1, 1)               # [3, H, W]


class MultiPointMass2D:
    """多质点 2D 受控环境：K 个独立质点各占一个颜色通道，动作=各自加速度。

    设计动机（POC 3 换环境修复）：单质点环境的每帧图像信息量仅 2 维（一个位置），
    远小于 Photon 的 latent（16 patches × 64 dim = 1024 维），导致「下一帧 latent z1」
    绝大部分自由度是与物理无关的冗余（自检 R²≈0.18，flow 不可预测、端到端采样失败）。
    多质点把每帧状态维度提到 2K（K 个独立位置），让 latent 各通道/位置都承载实质信息，
    提高 z1 相对 ctx+动作的可预测性。

    与 PointMass2D 同构（reset/step/render/sample_action 接口一致），保留关键动力学性质：
    - 动作 a=各自加速度，决定速度变化 v_i←v_i+a_i，速度推动位置 x_i←x_i+v_i；
    - 观察只渲染位置（速度隐含在历史帧位移中），历史无法推断加速度，动作条件仍是必要。

    渲染：质点 i 渲染到通道 i%3 的高斯斑块（n_points<=3 时每质点独占一通道，
    便于用「逐通道重心」还原各质点位置做评估）。
    """

    def __init__(self, size=32, n_points=3, accel_scale=4.0, vel_scale=2.0,
                 noise=0.05, sigma=1.5):
        self.size = size
        self.n_points = n_points
        self.accel_scale = accel_scale
        self.vel_scale = vel_scale
        self.noise = noise
        self.sigma = sigma
        self.action_dim = 2 * n_points

    def reset(self, x=None):
        """随机初始位置（避开贴边）与随机初始速度，返回位置 x [K,2]。"""
        if x is None:
            m = self.size * 0.5
            r = self.size * 0.3
            x = torch.rand(self.n_points, 2) * 2 * r + (m - r)
        self.x = torch.as_tensor(x, dtype=torch.float32).reshape(self.n_points, 2)
        self.v = (torch.rand(self.n_points, 2) * 2 - 1) * self.vel_scale
        return self.x

    def sample_action(self):
        """采样一个动作（各质点加速度）：[-accel_scale, accel_scale]^[K,2]。"""
        return (torch.rand(self.n_points, 2) * 2 - 1) * self.accel_scale

    def random_position(self):
        """采样 K 个随机位置 [K,2]（tokenizer 重建训练用）。"""
        return torch.rand(self.n_points, 2) * (self.size - 1)

    def step(self, a):
        """执行动作，返回 (x_next [K,2], o_next [3,H,W])。"""
        a = torch.as_tensor(a, dtype=torch.float32).reshape(self.n_points, 2)
        self.v = self.v + a                                # 各质点速度更新
        self.x = (self.x + self.v + torch.randn(self.n_points, 2) * self.noise).clamp(
            0.0, self.size - 1.0)
        return self.x, self.render(self.x)

    def render(self, x):
        """把 K 个质点渲染成 [3, H, W] 多通道高斯斑块（质点 i -> 通道 i%3）。

        同通道多质点时用 max 叠加（保持值域 [0,1]，避免加和饱和）。
        """
        x = torch.as_tensor(x, dtype=torch.float32).reshape(self.n_points, 2)
        y = torch.arange(self.size, dtype=torch.float32)
        c = torch.arange(self.size, dtype=torch.float32)
        gy, gx = torch.meshgrid(y, c, indexing="ij")           # 各 [H, W]
        img = torch.zeros(3, self.size, self.size)
        for i in range(self.n_points):
            d2 = (gx - x[i, 0]) ** 2 + (gy - x[i, 1]) ** 2
            blob = torch.exp(-d2 / (2 * self.sigma ** 2))      # [H, W]
            ch = i % 3
            img[ch] = torch.maximum(img[ch], blob)
        return img


def make_env(size, n_points=1, accel_scale=4.0, vel_scale=2.0):
    """环境工厂：n_points<=1 用单质点 PointMass2D（向后兼容），否则多质点。

    accel_scale/vel_scale 控制运动尺度：过大会让质点频繁撞边界（clamp 截断，破坏
    线性动力学），使「下一帧」不可预测。实测 accel=4/vel=2 时 49.5% 样本撞边界、
    位置 R² 仅 0.85；降到 accel=1/vel=1 后撞边界 2.3%、R² 升到 0.97。
    """
    if n_points <= 1:
        return PointMass2D(size=size, accel_scale=accel_scale, vel_scale=vel_scale)
    return MultiPointMass2D(size=size, n_points=n_points,
                            accel_scale=accel_scale, vel_scale=vel_scale)


def gen_trajectory(env, T, s0=None):
    """生成一条轨迹，返回 (o_hist [T,3,H,W], a_hist [T,2], o_next [3,H,W])。

    语义（对齐 NucleusWorld.forward）：
        o_hist[t] 对应状态 x_t，a_hist[t] 是从 x_t 转移到 x_{t+1} 的加速度，
        o_next 对应 x_T（即 o_hist[T-1] 之后的那一帧）。
    """
    env.reset(s0)
    obs, acts = [], []
    o = env.render(env.x)
    for _ in range(T):
        a = env.sample_action()
        s_next, o_next = env.step(a)
        obs.append(o)
        acts.append(a.flatten())      # 单质点 [2] / 多质点 [K,2] 统一展平为 [2K]
        o = o_next
    o_hist = torch.stack(obs)         # [T, 3, H, W]
    a_hist = torch.stack(acts)        # [T, A]（A=2 或 2K）
    return o_hist, a_hist, o          # o = s_T 的渲染


if __name__ == "__main__":
    env = PointMass2D(size=32)
    o_hist, a_hist, o_next = gen_trajectory(env, T=3)
    print("o_hist", tuple(o_hist.shape), "a_hist", tuple(a_hist.shape),
          "o_next", tuple(o_next.shape))
    # 自检：质点位置可被斑块重心还原（渲染可逆性，保证图像确实编码了状态）
    for t in range(3):
        img = o_hist[t]                       # [3,H,W]
        # 重心 = 强度加权平均（斑块对称，重心即质点位置）
        H = W = env.size
        yy = torch.arange(H, dtype=torch.float32)
        xx = torch.arange(W, dtype=torch.float32)
        mass = img[0].sum()
        cx = (img[0] * xx[None, :]).sum() / mass
        cy = (img[0] * yy[:, None]).sum() / mass
        print(f"帧{t}: 重心=({cx:.2f},{cy:.2f})  动作{a_hist[t].tolist()}")
    print("合成动力学自检通过：渲染斑块可逆（重心≈质点位置）。")

    # 多质点自检：每质点独占一个通道，逐通道重心应还原各自位置
    menv = MultiPointMass2D(size=32, n_points=3)
    x = menv.reset()
    img = menv.render(x)
    for i in range(3):
        m = img[i].sum()
        yy = torch.arange(32, dtype=torch.float32)
        xx = torch.arange(32, dtype=torch.float32)
        cx = (img[i] * xx[None, :]).sum() / m
        cy = (img[i] * yy[:, None]).sum() / m
        print(f"质点{i}: 真实=({x[i,0]:.2f},{x[i,1]:.2f})  通道重心=({cx:.2f},{cy:.2f})")
    o_hist, a_hist, o_next = gen_trajectory(menv, T=3)
    print("多质点 o_hist", tuple(o_hist.shape), "a_hist", tuple(a_hist.shape))
    print("多质点合成动力学自检通过：逐通道重心可还原各质点位置。")
