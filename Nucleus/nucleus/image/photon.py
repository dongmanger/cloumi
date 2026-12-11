"""NucleusPhoton（光子）：自回归连续 token 生图（NextStep-1 / FlowTok 风格）。

Nucleus 的「合光」半边（NucleusPrism 是「分光」理解，NucleusPhoton 是「合光」生成）：
    图像 → PatchEncoder（连续 token，不量化、不用 VAE）→ 序列建模 → PatchDecoder（还原图像）

设计依据（去 VAE / 去 VQ，回自回归）：
- FlowTok / V²Flow 证明：图像可压成「连续 token 序列」直接做序列建模，
  无需 VQ 离散化，也无需 VAE 的重建 decoder 之外的潜空间约束；
- NextStep-1 证明：自回归主干 + 连续 token 是可行的省算力生图路线。

本文件先落「连续 token 自编码骨架」（编码 → 建模 → 重建，MSE 闭环），
它是生图（及生视频）的基础组件，等价于「连续 tokenizer」——后续在其上接
自回归生成头与 flow matching（去噪）即可完成真正的 text-to-image。
"""
from ..text import backend as B
from ..multimodal.lens import BiSSMBlock


class PatchEncoder(B.nn.Module):
    """图像 → patch 连续 token：一次 Conv2d 完成 patch 化 + 投影（不量化）。"""

    def __init__(self, in_channels, dim, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.conv = B.nn.Conv2d(in_channels, dim, patch_size, patch_size)

    def forward(self, x):
        # x: [B, C, H, W] -> [B, N, dim]
        x = self.conv(x)                      # [B, dim, H/p, W/p]
        return x.flatten(2).transpose(1, 2)   # [B, N, dim]


class PatchDecoder(B.nn.Module):
    """连续 token → 图像：反卷积还原 patch（与 PatchEncoder 互逆）。"""

    def __init__(self, dim, out_channels, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.deconv = B.nn.ConvTranspose2d(dim, out_channels, patch_size, patch_size)

    def forward(self, z):
        # z: [B, N, dim] -> [B, C, H, W]
        B_, N, D = z.shape
        h = w = int(N ** 0.5)                 # 方形 patch 网格
        z = z.transpose(1, 2).reshape(B_, D, h, w)
        # 输出约束到 [0,1]（输入图像约定归一化到 [0,1]），避免重建越界与训练初期量级失配
        return B.torch.sigmoid(self.deconv(z))


class VQQuantizer(B.nn.Module):
    """VQ-VAE 量化层：连续 z -> 最近 codebook 向量 z_q（直通估计 + commitment loss）。

    作用（对世界模型生成头）：把「预测任意连续 latent 向量」变成「预测离散 code 的
    embedding」，消除连续自编码器 latent 的位置无关冗余自由度，让 flow/diffusion 的
    预测目标低熵、可预测（DIAMOND 用 VQ-VAE 的根本原因）。

    防 codebook collapse（关键）：
    - 量化前 LayerNorm 归一化 z，codebook 标准正态初始化，尺度匹配；
    - codebook 用 **EMA 更新**（van den Oord VQ-VAE 原始方案），而非梯度：每个 code 的
      值 = 被分配给它的 z 的指数移动平均，未命中的 code 不会被「饿死」，512 个 code
      都能被激活，避免「所有 z 坍缩到少数 code」。
    """

    def __init__(self, num_codes, dim, beta=0.25, ema_decay=0.99):
        super().__init__()
        self.num_codes = num_codes
        self.dim = dim
        self.beta = beta
        self.ema_decay = ema_decay
        self.norm = B.nn.LayerNorm(dim)
        # codebook 用 buffer（EMA 更新，不参与梯度）；初始随机，首次 forward 用数据聚类初始化
        self.register_buffer("codebook", B.torch.randn(num_codes, dim))
        self.register_buffer("ema_count", B.torch.zeros(num_codes))
        self.register_buffer("ema_sum", B.torch.zeros(num_codes, dim))
        self.register_buffer("_initialized", B.torch.zeros(1))

    def forward(self, z):
        # z: [B, N, dim] -> (z_q: [B, N, dim], loss: 标量)
        z = self.norm(z)                                     # 归一化，与 codebook 尺度匹配
        flat = z.reshape(-1, self.dim)                       # [B*N, dim]
        with B.torch.no_grad():
            # 量化选择不可导，codebook 也不进梯度图（EMA 更新），全部在 no_grad 里做
            d = (flat.pow(2).sum(1, keepdim=True)
                 + self.codebook.pow(2).sum(1)[None, :]
                 - 2.0 * flat @ self.codebook.t())           # [B*N, K] 平方欧氏距离
            idx = d.argmin(dim=1)                            # [B*N] 最近 code
            z_q_raw = self.codebook[idx].view_as(z)          # [B, N, dim]（无梯度）
            if self.training:
                onehot = B.F.one_hot(idx, self.num_codes).float()  # [B*N, K]
                count = onehot.sum(0)                              # [K]
                sum_z = onehot.t() @ flat                          # [K, dim]
                if self._initialized[0] < 0.5:
                    self.ema_count.copy_(count)
                    self.ema_sum.copy_(sum_z)
                    self._initialized[0] = 1.0
                else:
                    self.ema_count.mul_(self.ema_decay).add_(count * (1.0 - self.ema_decay))
                    self.ema_sum.mul_(self.ema_decay).add_(sum_z * (1.0 - self.ema_decay))
                n = self.ema_count.clamp(min=1e-8).unsqueeze(1)
                self.codebook.copy_(self.ema_sum / n)         # EMA 更新 codebook

        # 直通估计：前向用量化值 z_q_raw，反向梯度直通回 z
        z_q = z + (z_q_raw - z).detach()
        loss = self.beta * B.F.mse_loss(z_q, z.detach())      # commitment loss
        return z_q, loss


class NucleusPhoton(B.nn.Module):
    """NucleusPhoton（光子）：连续 token 生图自编码骨架（可选 VQ 离散化）。

    图像 → PatchEncoder → N 层双向 SSM（连续 token 序列建模）→ [VQ 量化] → PatchDecoder → 重建。
    默认 codebook_size=0 为纯连续 token（FlowTok 路线）；设 codebook_size>0 时加 VQ 层，
    把 latent 量化成离散 code（DIAMOND 路线，用于世界模型生成头的可预测目标）。
    """

    def __init__(self, img_size=64, patch_size=8, in_channels=3, dim=128,
                 depth=8, d_state=16, dropout=0.0, codebook_size=0, vq_beta=0.25,
                 bottleneck=0):
        super().__init__()
        assert img_size % patch_size == 0, "img_size 必须能被 patch_size 整除"
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.encoder = PatchEncoder(in_channels, dim, patch_size)
        # 位置编码：BiSSM 是顺序敏感的，但 2D 图 row-major flatten 会打散空间邻接，
        # 加可学 pos_embed 显式注入 patch 空间位置（与 NucleusLens 一致）。
        self.pos_embed = B.nn.Parameter(B.torch.zeros(1, self.n_patches, dim))
        self.layers = B.nn.ModuleList([
            BiSSMBlock(dim, d_state, dropout) for _ in range(depth)
        ])
        self.decoder = PatchDecoder(dim, in_channels, patch_size)
        self.codebook_size = codebook_size
        self.vq = VQQuantizer(codebook_size, dim, vq_beta) if codebook_size > 0 else None
        # 信息瓶颈：encode 末尾把每个 token 压到 bottleneck 维再升回 dim，强制丢弃
        # 「与重建无关的冗余自由度」（自编码器只约束 decode、不约束 latent，闲置维度
        # 对世界模型是不可预测噪声）。bottleneck=0 表示不启用（原行为）。
        self.bottleneck = bottleneck
        if bottleneck > 0:
            self.to_bott = B.nn.Linear(dim, bottleneck)
            self.from_bott = B.nn.Linear(bottleneck, dim)

    def encode(self, x):
        """图像 -> latent z（decoder 输入，含 pos_embed + BiSSM 序列建模，未量化）。"""
        z = self.encoder(x) + self.pos_embed  # [B, N, dim] 连续 token + 位置编码
        for blk in self.layers:
            z = blk(z)                        # 双向 SSM 序列建模
        if self.bottleneck > 0:
            z = self.from_bott(self.to_bott(z))   # 瓶颈往返：有效自由度压到 bottleneck 维
        return z                              # [B, N, dim]

    def encode_vq(self, x):
        """图像 -> (量化 latent z_q, vq_loss)。codebook_size=0 时返回 (z, 0)。"""
        z = self.encode(x)
        if self.vq is None:
            return z, B.torch.zeros((), device=z.device)
        return self.vq(z)

    def decode(self, z):
        """latent z -> 图像 [B, C, H, W]。"""
        return self.decoder(z)

    def forward(self, x):
        # 重建闭环；带 VQ 时用量化后的 z_q 重建（即 VQ-VAE 的重建目标）
        z = self.encode(x)
        if self.vq is not None:
            z, _ = self.vq(z)
        return self.decode(z)                 # [B, C, H, W] 重建


if __name__ == "__main__":
    photon = NucleusPhoton(img_size=64, patch_size=8, dim=128, depth=4, d_state=16)
    n = sum(p.numel() for p in photon.parameters())
    x = B.torch.randn(2, 3, 64, 64)
    recon = photon(x)
    print(f"输入 {tuple(x.shape)} -> 重建 {tuple(recon.shape)}")
    print(f"参数量: {n:,}")
    assert recon.shape == x.shape, recon.shape
    loss = B.F.mse_loss(recon, x)
    loss.backward()
    assert photon.encoder.conv.weight.grad is not None, "梯度未回传"
    print(f"NucleusPhoton 自检通过：连续 token 重建闭环正常（MSE={loss.item():.4f}）。")
