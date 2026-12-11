"""NucleusPrism（棱镜）：多模态视觉-语言理解架构。

Nucleus 的「眼睛 + 桥 + 脑」：
    NucleusLens（视觉编码器）→ Projector（跨模态桥）→ HelixLM（语言主干）

- NucleusLens 把图像变成视觉 token [B, 1+N, embed_lens]（见 lens.py）；
- Projector 把视觉 token 对齐到 HelixLM 的 embedding 维度（LLaVA 式 2 层 MLP）；
- HelixLM 复用其 layers / ln_final / out_head，只绕过 tok_emb（视觉 token 已由
  projector 得到 embedding，文本 token 单独走 tok_emb）。

两阶段训练（业界标准，参照 Xmodel-VLM / LLaVA）：
    阶段 1 对齐：冻结 NucleusLens + HelixLM，只训 Projector，用 image-caption 数据；
    阶段 2 微调：解冻 HelixLM，做多模态指令 SFT（VQA / 图文对话）。
"""
from ..text import backend as B
from .lens import NucleusLens


class Projector(B.nn.Module):
    """跨模态桥：把视觉 token 从 NucleusLens 维度对齐到 HelixLM 维度（LLaVA 式 2 层 MLP）。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.ln = B.nn.LayerNorm(in_dim)
        self.mlp = B.nn.Sequential(
            B.nn.Linear(in_dim, out_dim),
            B.nn.GELU(),
            B.nn.Linear(out_dim, out_dim),
        )
        # 输出端对齐：归一化到单位方差后乘可学习缩放，把视觉 token 尺度对齐到
        # 文本 embedding（实测文本 tok_emb std≈0.06，而 mlp 输出 std≈1.1，差 ~17x）。
        # 不加这层的话，视觉 token 的量级会被 HelixBlock 的 pre-LN 当作 outlier 压制。
        self.out_norm = B.nn.LayerNorm(out_dim, elementwise_affine=False)
        self.scale = B.nn.Parameter(B.torch.tensor(0.06))

    def forward(self, x):
        # x: [B, N, in_dim] -> [B, N, out_dim]
        return self.out_norm(self.mlp(self.ln(x))) * self.scale


class NucleusPrism(B.nn.Module):
    """NucleusPrism（棱镜）：NucleusLens + Projector + HelixLM 的多模态理解模型。

    forward(img, text_tokens) -> logits [B, P+T, vocab]
    前 P 个位置是视觉 token，后 T 个位置是文本 token；训练时只对文本段算
    自回归交叉熵（视觉 token 作条件前缀，不参与 next-token 损失）。

    pool_grid > 0 时把 NucleusLens 的 N 个 patch token 自适应平均池化成
    pool_grid×pool_grid 个（另加 CLS 全局 token）。HelixLM 的局部窗口是唯一
    的精确召回通路（多尺度 SSM 的每步衰减 ≈0.5，有效记忆仅约 2 步），
    视觉前缀必须压到窗口能覆盖的长度，否则文本位置根本看不到图。
    """

    def __init__(self, lens, llm, pool_grid=0):
        super().__init__()
        self.lens = lens
        self.llm = llm
        self.pool_grid = pool_grid
        self.side = int(round(lens.n_patches ** 0.5))
        self.vis_len = (1 + pool_grid * pool_grid) if pool_grid else (1 + lens.n_patches)
        llm_dim = self.llm.tok_emb.weight.shape[1]   # HelixLM 的 embed 维度
        self.projector = Projector(lens.embed, llm_dim)

    def _run_llm(self, h):
        """复用 HelixLM 的 layers / ln_final / out_head，绕开 tok_emb（视觉已投影）。"""
        # 块级梯度检查点：与 HelixLM._run_layers 一致，训练时重算每块前向省显存。
        use_ckpt = self.llm.grad_checkpoint and self.training

        def _block(blk, x):
            if use_ckpt:
                return B.torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            return blk(x)

        if self.llm.shared_layers:
            blk = self.llm.layers[0]
            for _ in range(self.llm.num_layers):
                h = _block(blk, h)
        else:
            for blk in self.llm.layers:
                h = _block(blk, h)
        h = self.llm.ln_final(h)
        return self.llm.out_head(h)

    def _vision(self, img):
        """图像 -> 已对齐到 LLM 维度的视觉 token [B, vis_len, llm_dim]。"""
        vis = self.lens(img)                         # [B, 1+N, embed_lens]
        g = self.pool_grid
        if g:
            cls = vis[:, :1, :]
            patches = vis[:, 1:, :]                                  # [B, N, embed]
            grid = patches.transpose(1, 2).reshape(
                patches.shape[0], -1, self.side, self.side)          # [B, embed, s, s]
            grid = B.F.adaptive_avg_pool2d(grid, (g, g))             # [B, embed, g, g]
            vis = B.torch.cat([cls, grid.flatten(2).transpose(1, 2)], dim=1)
        return self.projector(vis)

    def forward(self, img, text_tokens):
        vis = self._vision(img)                      # [B, P, embed_llm]
        txt = self.llm.tok_emb(text_tokens)          # [B, T, embed_llm]
        h = B.torch.cat([vis, txt], dim=1)           # [B, P+T, embed_llm]
        return self._run_llm(h)                      # [B, P+T, vocab]


if __name__ == "__main__":
    from ..text.helix import HelixLM

    # 最小自检：小 NucleusLens + 小 HelixLM，跑通 forward 形状
    lens = NucleusLens(img_size=64, patch_size=16, embed=32, depth=2, d_state=8)
    llm = HelixLM(vocab_size=100, embed=64, num_layers=2, max_seq=32, dropout=0.0)
    prism = NucleusPrism(lens, llm)

    img = B.torch.randn(1, 3, 64, 64)
    txt = B.torch.randint(0, 100, (1, 8))
    logits = prism(img, txt)
    # 1 + (64/16)^2 + 8 = 1 + 16 + 8 = 25
    print(f"logits 形状: {tuple(logits.shape)}")
    assert logits.shape == (1, 1 + 16 + 8, 100), logits.shape
    print("NucleusPrism 自检通过：NucleusLens → Projector → HelixLM 链路正常。")
