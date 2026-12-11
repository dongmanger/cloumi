"""NucleusLens（透镜）：双向 SSM 视觉编码器（Vim 式）。

NucleusPrism 多模态架构的「眼睛」：把图像变成视觉 token 序列，供 projector 桥接进
HelixLM 语言主干。

设计要点（对应 Vim / Vision Mamba）：
- 图像是 2D，MambaSSM 是 1D 序列模型，flatten 后丢失 2D 结构；
- 用「双向扫描」（前向 + 反向各一次）补偿：反向 = 序列 flip 后再 scan 再 flip；
- 复用 MambaSSM 的输入依赖 Δ/B/C 与并行关联扫描（associative_scan），
  前向 / 反向共享同一套参数（SSM 位置无关）。

相比标准 ViT 的收益：注意力矩阵 O(N²) 显存与 FLOPs → SSM O(N)，
同参数量下更省显存（长序列 / 高分辨率时显著）。
"""
from ..text import backend as B
from ..text.mamba import MambaSSM


class BiSSM(B.nn.Module):
    """双向选择性状态空间：前向 + 反向各一次扫描，结果相加（Vim 核心）。"""

    def __init__(self, d_inner, d_state):
        super().__init__()
        self.ssm = MambaSSM(d_inner, d_state)

    def forward(self, x):
        # x: [B, T, D]
        y_fwd = self.ssm(x)
        y_rev = self.ssm(x.flip(dims=[1])).flip(dims=[1])
        return y_fwd + y_rev


class BiSSMBlock(B.nn.Module):
    """NucleusLens 基本块：LayerNorm → 双向 SSM → 残差（ViT 式，去掉 MLP 保持轻量）。"""

    def __init__(self, embed, d_state, dropout=0.0):
        super().__init__()
        self.ln = B.nn.LayerNorm(embed)
        self.bi_ssm = BiSSM(embed, d_state)
        self.dropout = B.nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.bi_ssm(self.ln(x)))


class NucleusLens(B.nn.Module):
    """NucleusLens（透镜）：双向 SSM 视觉编码器。

    图像 [B, C, H, W] → patch 化 → [CLS] + 位置编码 → N 层双向 SSM → 视觉 token。
    输出 [B, 1+N, embed]：[CLS] 是全局表征，其余 N 个是 patch token。
    """

    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed=192,
                 depth=12, d_state=16, dropout=0.0):
        super().__init__()
        assert img_size % patch_size == 0, "img_size 必须能被 patch_size 整除"
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.embed = embed
        # patch 化 + 投影：一次 Conv2d（ViT 标准做法）
        self.patch_embed = B.nn.Conv2d(in_channels, embed, patch_size, patch_size)
        self.cls_token = B.nn.Parameter(B.torch.zeros(1, 1, embed))
        self.pos_embed = B.nn.Parameter(B.torch.zeros(1, self.n_patches + 1, embed))
        self.layers = B.nn.ModuleList([
            BiSSMBlock(embed, d_state, dropout) for _ in range(depth)
        ])
        self.norm = B.nn.LayerNorm(embed)
        self._init_weights()

    def _init_weights(self):
        B.nn.init.normal_(self.cls_token, std=0.02)
        B.nn.init.normal_(self.pos_embed, std=0.02)
        B.nn.init.normal_(self.patch_embed.weight, std=0.02)
        if self.patch_embed.bias is not None:
            B.nn.init.zeros_(self.patch_embed.bias)

    def forward(self, x):
        # x: [B, C, H, W]
        B_ = x.shape[0]
        x = self.patch_embed(x)               # [B, embed, H/p, W/p]
        x = x.flatten(2).transpose(1, 2)      # [B, N, embed]
        cls = self.cls_token.expand(B_, -1, -1)
        x = B.torch.cat([cls, x], dim=1)      # [B, 1+N, embed]
        x = x + self.pos_embed
        for blk in self.layers:
            x = blk(x)
        return self.norm(x)                   # [B, 1+N, embed]


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # 自检：forward 形状 + 梯度流动 + 参数量
    lens = NucleusLens(img_size=224, patch_size=16, embed=96, depth=6, d_state=16)
    n = count_params(lens)
    x = B.torch.randn(2, 3, 224, 224)
    out = lens(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")
    print(f"参数量: {n:,}")
    assert out.shape == (2, lens.n_patches + 1, 96), out.shape
    # 梯度流动检查（SSM scan 可微）
    out.sum().backward()
    g = lens.cls_token.grad
    assert g is not None and g.abs().sum() > 0, "cls_token 梯度未回传"
    print("NucleusLens 自检通过：形状正确、梯度可回传。")
