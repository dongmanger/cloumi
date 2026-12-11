"""Wave Flow Matching（波流匹配）：在 Wave latent 空间做条件/无条件生成。

原理（Rectified Flow / Flow Matching）：
- 真实视频 x -> Wave.encode(x) 得 latent z1（decoder 输入）；
- 采样噪声 z0 ~ N(0,I)、时间 t ~ U[0,1]，构造线性插值 z_t = (1-t)z0 + t z1；
- 网络 v_theta(z_t, t) 预测速度场 v = z1 - z0（直线路径），训练 MSE(v_theta, z1 - z0)；
- 采样（生成）：z0 ~ N(0,I) 出发，用 Euler 沿 v_theta 积分 t:0->1 得 z1，再 Wave.decode(z1) 成视频。

这是把「重建 tokenizer」升级成「生成模型」的最小闭环：复用已训好的 encoder/decoder，
只在 latent 空间训练一个带时间调制的速度场网络。
"""
from ..text import backend as B
from ..multimodal.lens import BiSSM


class TimeEmbed(B.nn.Module):
    """sin/cos 时间嵌入 -> MLP（DiT 风格）。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = B.nn.Sequential(
            B.nn.Linear(dim, dim * 4),
            B.nn.SiLU(),
            B.nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        # t: 标量 / [B] / [B,1] -> [B, dim]
        if t.dim() == 0:
            t = t[None, None]
        elif t.dim() == 1:
            t = t[:, None]
        t = t.float()
        half = self.dim // 2
        freqs = B.torch.exp(
            -B.torch.log(B.torch.tensor(10000.0, device=t.device))
            * B.torch.arange(half, device=t.device).float() / half
        )
        args = t * freqs                      # [B, half]
        emb = B.torch.cat([B.torch.sin(args), B.torch.cos(args)], dim=-1)  # [B, dim]
        return self.mlp(emb)


class AdaLNBiSSMBlock(B.nn.Module):
    """带 adaLN 时间调制的双向 SSM 块：scale/shift 由 t_emb 产生。"""

    def __init__(self, dim, d_state, time_dim):
        super().__init__()
        self.ln = B.nn.LayerNorm(dim, elementwise_affine=False)
        self.bi_ssm = BiSSM(dim, d_state)
        self.ada = B.nn.Linear(time_dim, dim * 2)  # scale + shift

    def forward(self, x, t_emb):
        # x: [B, N, dim], t_emb: [B, time_dim]
        scale, shift = self.ada(B.F.silu(t_emb)).chunk(2, dim=-1)  # 各 [B, dim]
        h = self.ln(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return x + self.bi_ssm(h)


class WaveFlowMatcher(B.nn.Module):
    """在 latent [B, N, dim] 空间预测 flow matching 速度场 v = z1 - z0。"""

    def __init__(self, dim, depth, d_state, time_dim=128):
        super().__init__()
        self.dim = dim
        self.time_embed = TimeEmbed(time_dim)
        self.in_proj = B.nn.Linear(dim, dim)
        self.layers = B.nn.ModuleList([
            AdaLNBiSSMBlock(dim, d_state, time_dim) for _ in range(depth)
        ])
        self.out_proj = B.nn.Linear(dim, dim)
        # 零初始化输出：初始速度=0，训练更稳（等价于先学恒等）
        B.nn.init.zeros_(self.out_proj.weight)
        B.nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t, t):
        t_emb = self.time_embed(t)           # [B, time_dim]
        h = self.in_proj(z_t)
        for blk in self.layers:
            h = blk(h, t_emb)
        return self.out_proj(h)              # [B, N, dim] 速度场


@B.torch.no_grad()
def sample_video(flow, wave, num_frames, n_steps=20, device="cpu", seed=None):
    """从高斯噪声采样生成视频：z0 -> Euler 积分 -> Wave.decode。

    返回 [C, T, H, W] numpy（[0,1]）与首帧便于可视化。
    """
    if seed is not None:
        B.torch.manual_seed(seed)
    flow.eval()
    wave.eval()
    n_tokens = wave.n_tokens
    dim = flow.dim
    z = B.torch.randn(1, n_tokens, dim, device=device)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = B.torch.tensor([i * dt], device=device)
        v = flow(z, t)                       # [1, N, dim]
        z = z + v * dt
    x = wave.decode(z)[0].cpu().numpy()      # [C, T, H, W]
    return x


if __name__ == "__main__":
    # 自检：形状 + 梯度 + 采样闭环
    from .wave import NucleusWave
    wave = NucleusWave(num_frames=8, img_size=32, t_patch=2, patch_size=8,
                       dim=64, depth=3, d_state=16)
    flow = WaveFlowMatcher(dim=64, depth=3, d_state=16, time_dim=64)

    x = B.torch.randn(2, 3, 8, 32, 32)
    z1 = wave.encode(x)
    print("latent:", tuple(z1.shape), "n_tokens:", wave.n_tokens)

    z0 = B.torch.randn_like(z1)
    t = B.torch.rand(2)
    z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
    v = flow(z_t, t)
    print("velocity:", tuple(v.shape))
    loss = B.F.mse_loss(v, z1 - z0)
    loss.backward()
    assert flow.out_proj.weight.grad is not None, "梯度未回传"
    print(f"WaveFlowMatcher 自检通过：速度场形状正确、梯度可回传（loss={loss.item():.4f}）")

    vid = sample_video(flow, wave, num_frames=8, n_steps=4, device="cpu", seed=0)
    print("采样生成视频:", tuple(vid.shape))
