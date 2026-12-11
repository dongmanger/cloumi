"""NucleusWave（波）：时序连续 token 生视频（SSM 视频世界模型风格）。

Nucleus 的「光的波动性」半边：NucleusPhoton（光子，粒子性）= 生图（静态帧），
NucleusWave（波，波动性）= 生视频（运动序列），呼应光的波粒二象性，且与 Nucleus
（原子核）同属物理。

设计依据（M4V / Long-Context SSM Video World Model）：
- 视频是 3D 数据 [B, T, C, H, W]，先做「时空 patch 化」（时间 + 空间一起切）；
- 用 SSM 建模时空 token 序列——Mamba 块比 attention 减少 45% FLOPs，
  且 SSM 状态 O(1) 对长时序（多帧）天然友好。

本文件先落「时序连续 token 自编码骨架」（3D patch → SSM → 重建），
是生视频的基础组件，等价于「时空连续 tokenizer」。
"""
from ..text import backend as B
from ..multimodal.lens import BiSSMBlock


class PatchEncoder3D(B.nn.Module):
    """视频 → 时空 patch 连续 token：Conv3d 一次完成时空 patch 化 + 投影。"""

    def __init__(self, in_channels, dim, t_patch, patch_size):
        super().__init__()
        k = (t_patch, patch_size, patch_size)
        self.conv = B.nn.Conv3d(in_channels, dim, kernel_size=k, stride=k)

    def forward(self, x):
        # x: [B, C, T, H, W] -> [B, N, dim]
        x = self.conv(x)                      # [B, dim, T/tp, H/p, W/p]
        return x.flatten(2).transpose(1, 2)   # [B, N, dim]


class PatchDecoder3D(B.nn.Module):
    """时空连续 token → 视频：上采样 + 跨块卷积平滑，消除块状伪影。

    原实现用单个 kernel=stride 的 ConvTranspose3d 直接还原：patch 之间不重叠、
    无跨块混合，输出是 patch_size×patch_size 的硬色块（观感「4x4 色块」）。
    现在改成：反卷积上采样 → 两层 3x3 卷积跨块平滑 → sigmoid。
    """

    def __init__(self, dim, out_channels, t_patch, patch_size, grid):
        super().__init__()
        k = (t_patch, patch_size, patch_size)
        self.grid = grid                      # (t_grid, h_grid, w_grid)
        self.up = B.nn.ConvTranspose3d(dim, dim, kernel_size=k, stride=k)
        self.smooth = B.nn.Sequential(
            B.nn.Conv3d(dim, dim, 3, padding=1),
            B.nn.SiLU(),
            B.nn.Conv3d(dim, out_channels, 3, padding=1),
        )

    def forward(self, z):
        # z: [B, N, dim] -> [B, C, T, H, W]
        B_, N, D = z.shape
        tg, hg, wg = self.grid
        z = z.transpose(1, 2).reshape(B_, D, tg, hg, wg)
        z = self.up(z)                        # [B, dim, T, H, W]
        # 输出约束到 [0,1]（输入视频约定归一化到 [0,1]）
        return B.torch.sigmoid(self.smooth(z))


class NucleusWave(B.nn.Module):
    """NucleusWave（波）：时序连续 token 生视频自编码骨架。

    视频 → PatchEncoder3D → N 层双向 SSM（时空 token 序列建模）→ PatchDecoder3D → 重建。
    当前为「重建闭环」：MSE(video, decode(encode(video))) 可训练，验证时空连续 token
    表达视频信息；text-to-video 的自回归生成头 + flow matching 在下一步接入。
    """

    def __init__(self, num_frames=8, img_size=32, t_patch=2, patch_size=8,
                 in_channels=3, dim=128, depth=6, d_state=16, dropout=0.0):
        super().__init__()
        assert num_frames % t_patch == 0 and img_size % patch_size == 0, \
            "num_frames/img_size 必须能被对应 patch 整除"
        t_grid = num_frames // t_patch
        h_grid = w_grid = img_size // patch_size
        self.grid = (t_grid, h_grid, w_grid)
        self.n_tokens = t_grid * h_grid * w_grid
        self.encoder = PatchEncoder3D(in_channels, dim, t_patch, patch_size)
        # 位置编码：时空 token 的 flatten 顺序打散 3D 邻接，加可学 pos_embed 显式注入位置
        self.pos_embed = B.nn.Parameter(B.torch.zeros(1, self.n_tokens, dim))
        self.layers = B.nn.ModuleList([
            BiSSMBlock(dim, d_state, dropout) for _ in range(depth)
        ])
        self.decoder = PatchDecoder3D(dim, in_channels, t_patch, patch_size, self.grid)

    def encode(self, x):
        """视频 -> latent z（decoder 输入，含 pos_embed + BiSSM 时空建模）。"""
        z = self.encoder(x) + self.pos_embed  # [B, N, dim] 时空 token + 位置编码
        for blk in self.layers:
            z = blk(z)                        # 双向 SSM 时空序列建模
        return z                              # [B, N, dim]

    def decode(self, z):
        """latent z -> 视频 [B, C, T, H, W]。"""
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))    # [B, C, T, H, W] 重建


if __name__ == "__main__":
    wave = NucleusWave(num_frames=8, img_size=32, t_patch=2, patch_size=8, dim=64, depth=4, d_state=16)
    n = sum(p.numel() for p in wave.parameters())
    x = B.torch.randn(2, 3, 8, 32, 32)        # [B, C, T, H, W]
    recon = wave(x)
    print(f"输入 {tuple(x.shape)} -> 重建 {tuple(recon.shape)}")
    print(f"参数量: {n:,}")
    assert recon.shape == x.shape, recon.shape
    loss = B.F.mse_loss(recon, x)
    loss.backward()
    assert wave.encoder.conv.weight.grad is not None, "梯度未回传"
    print(f"NucleusWave 自检通过：时空连续 token 重建闭环正常（MSE={loss.item():.4f}）。")
