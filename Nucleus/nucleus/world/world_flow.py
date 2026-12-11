"""WorldFlowMatcher（世界流匹配）：动作条件 flow matching 世界模型生成头（POC 3）。

把 NucleusWorld 的「latent 预测」升级为「latent 生成」：在 Photon 的连续 token 空间
（可 decode 成画面）做动作条件 flow matching，预测下一帧 token，再 decode 成「想象画面」。

DIAMOND 路线，但换 Cloumi 的部件：
- tokenizer 用 NucleusPhoton（连续 token，去 VAE/去 VQ），替代 DIAMOND 的 VQ-VAE；
- 生成用 flow matching（直线路径 + 速度场 + Euler 积分），替代 DIAMOND 的 diffusion；
- 条件注入用「当前帧 token 拼接 + 动作 adaLN」，契合 SSM 序列建模（无需 cross-attention）。

训练：x_t（当前帧）-> ctx = Photon.encode(x_t)；x_{t+1}（下一帧）-> z1 = Photon.encode(x_{t+1})；
      z0 ~ N(0,I)、t ~ U[0,1]，z_t = (1-t)z0 + t z1；网络 v(z_t, t, ctx, a_t) 预测 v = z1 - z0。
采样：从 z0 沿 v 做 Euler 积分 t:0->1 得 z1，再 Photon.decode(z1) 成下一帧画面。
"""
from ..text import backend as B
from ..video.wave_flow import TimeEmbed, AdaLNBiSSMBlock


class WorldFlowMatcher(B.nn.Module):
    """动作条件 flow matching 头：历史帧 token + 动作 -> 下一帧 token 的速度场。

    - 条件注入：当前帧 token（ctx）拼接到噪声化下一帧 z_t 前，BiSSM 序列建模让
      ctx 的状态信息（质点位置）流入 z_t 的去噪；动作经 action_proj 与时间嵌入相加，
      作为 adaLN 调制信号（决定「往哪动」）。
    - 输出只取 z_t 部分的 token，经零初始化 out_proj 得到速度场 v（初始速度=0，训练稳）。
    """

    def __init__(self, dim, depth, d_state, action_dim, time_dim=128):
        super().__init__()
        self.dim = dim
        self.time_embed = TimeEmbed(time_dim)
        self.action_proj = B.nn.Sequential(
            B.nn.Linear(action_dim, time_dim),
            B.nn.SiLU(),
            B.nn.Linear(time_dim, time_dim),
        )
        self.in_proj = B.nn.Linear(dim, dim)
        self.layers = B.nn.ModuleList([
            AdaLNBiSSMBlock(dim, d_state, time_dim) for _ in range(depth)
        ])
        self.out_proj = B.nn.Linear(dim, dim)
        # 零初始化输出：初始速度=0，训练更稳（等价于先学恒等）
        B.nn.init.zeros_(self.out_proj.weight)
        B.nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t, t, ctx, action):
        # z_t: [B, N, dim] 噪声化下一帧 latent
        # ctx: [B, C, dim] 历史帧 latent 堆叠（条件，已归一化；C = ctx_len * N，ctx_len>=1）
        # action: [B, A]
        t_emb = self.time_embed(t) + self.action_proj(action)   # [B, time_dim]
        ctx_len = ctx.shape[1]
        h = B.torch.cat([ctx, z_t], dim=1)                      # [B, ctx_len+N, dim] 条件拼接
        h = self.in_proj(h)
        for blk in self.layers:
            h = blk(h, t_emb)
        h = h[:, ctx_len:]                                      # [B, N, dim] 取 z_t 部分
        # 关键：-z_t 直通残差，把「抵消输入噪声 z0」交给恒等项，网络专注预测 z1（下一帧
        # latent）。否则 velocity 参数化下网络会卡在「抵消 z0」的局部最优（cos(v,-z0)≈0.85
        # 但 cos(v+z0,z1)≈0），学不会从 ctx+a 生成目标。
        return self.out_proj(h) - z_t                           # [B, N, dim] 速度场


@B.torch.no_grad()
def sample_next_frame(flow, photon, ctx_frames, action, z_mean, z_std,
                      n_steps=20, device="cpu", seed=None):
    """给定历史帧堆叠 + 动作，采样生成下一帧画面（Euler 积分 flow matching）。

    ctx_frames: [K, C, H, W]（K 帧历史，速度信息可从帧间位移推断）或单帧 [C, H, W]；
    action: [A]；返回: [C, H, W] numpy（[0,1]）。
    """
    if seed is not None:
        B.torch.manual_seed(seed)
    flow.eval()
    photon.eval()

    if ctx_frames.dim() == 3:
        ctx_frames = ctx_frames.unsqueeze(0)                    # [1, C, H, W]
    ctx = photon.encode(ctx_frames)                             # [K, N, dim]
    if photon.vq is not None:
        ctx = photon.vq(ctx)[0]                                 # 量化历史帧 latent
    ctx = ctx.flatten(0, 1).unsqueeze(0)                        # [1, K*N, dim] 历史堆叠
    ctx = (ctx - z_mean) / z_std                                # 归一化条件
    a = action.unsqueeze(0)                                     # [1, A]

    N = photon.n_patches
    dim = flow.dim
    z = B.torch.randn(1, N, dim, device=device)                 # z0 ~ N(0,1)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = B.torch.tensor([i * dt], device=device)
        v = flow(z, t, ctx, a)                                  # [1, N, dim]
        z = z + v * dt
    z1 = z * z_std + z_mean                                     # 反归一化
    if photon.vq is not None:
        z1 = photon.vq(z1)[0]                                   # 量化到最近 code（与训练目标一致）
    return photon.decode(z1)[0].cpu().numpy()                   # [C, H, W]


if __name__ == "__main__":
    # 自检：形状 + 梯度 + 采样闭环
    from ..image.photon import NucleusPhoton
    photon = NucleusPhoton(img_size=32, patch_size=8, dim=64, depth=3, d_state=16)
    flow = WorldFlowMatcher(dim=64, depth=3, d_state=16, action_dim=2, time_dim=64)

    ctx = B.torch.randn(2, photon.n_patches, 64)                # 当前帧 latent
    z1 = B.torch.randn(2, photon.n_patches, 64)                 # 下一帧 latent
    a = B.torch.randn(2, 2)

    z0 = B.torch.randn_like(z1)
    t = B.torch.rand(2)
    z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
    v = flow(z_t, t, ctx, a)
    print("velocity:", tuple(v.shape))
    loss = B.F.mse_loss(v, z1 - z0)
    loss.backward()
    assert flow.out_proj.weight.grad is not None, "梯度未回传"
    print(f"WorldFlowMatcher 自检通过：速度场形状正确、梯度可回传（loss={loss.item():.4f}）")

    # 采样闭环
    frame = B.torch.rand(3, 32, 32)
    z_mean = B.torch.zeros(64)
    z_std = B.torch.ones(64)
    nxt = sample_next_frame(flow, photon, frame, B.torch.randn(2), z_mean, z_std,
                            n_steps=4, device="cpu", seed=0)
    print("采样生成下一帧:", tuple(nxt.shape))
