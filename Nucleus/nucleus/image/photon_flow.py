"""NucleusPhoton Flow Matching（光子流匹配）：在 Photon latent 空间做 text-to-image。

复用 WaveFlowMatcher 的 flow matching 思路（直线路径 + 速度场），在此基础上加入
文本条件：中文 caption -> TextEncoder -> 全局条件向量 c，通过 adaLN 注入每个
BiSSM 块（与时间嵌入相加调制），实现「自然语言 -> 新图」。

流程：
    训练：图像 x -> Photon.encode 得 z1；z0 ~ N(0,I)、t ~ U[0,1]，z_t = (1-t)z0 + t z1；
          网络 v_theta(z_t, t, c) 预测 v = z1 - z0，MSE 训练。
    采样：z0 ~ N(0,I) 出发，沿 v_theta(·, t, c) 做 Euler 积分 t:0->1 得 z1，
          再 Photon.decode(z1) 成图（c = 编码后的 prompt 条件）。
"""
from ..text import backend as B
from ..multimodal.lens import BiSSMBlock
from ..video.wave_flow import TimeEmbed, AdaLNBiSSMBlock

SOS = 2
EOS = 3
PAD = 0


class TextEncoder(B.nn.Module):
    """中文 prompt -> 全局文本条件向量 [B, dim]。

    tok_emb -> 若干层双向 SSM -> LayerNorm -> mask 感知的 mean pooling。
    """

    def __init__(self, vocab_size, dim, depth, d_state):
        super().__init__()
        self.tok_emb = B.nn.Embedding(vocab_size, dim)
        self.layers = B.nn.ModuleList([
            BiSSMBlock(dim, d_state) for _ in range(depth)
        ])
        self.norm = B.nn.LayerNorm(dim)

    def forward(self, ids, mask):
        # ids: [B, L] long；mask: [B, L] float（1=有效，0=pad）
        x = self.tok_emb(ids)                  # [B, L, dim]
        for blk in self.layers:
            x = blk(x)                         # 双向 SSM 序列建模
        x = self.norm(x)                       # [B, L, dim]
        m = mask.unsqueeze(-1)                 # [B, L, 1]
        denom = m.sum(1).clamp_min(1.0)        # [B, 1]
        return (x * m).sum(1) / denom          # [B, dim]


class PhotonFlowMatcher(B.nn.Module):
    """在 Photon latent [B, N, dim] 空间预测 flow matching 速度场 v = z1 - z0。

    cond_dim 为 None 时退化为无条件生成；否则把文本条件投影到 time_dim 空间，
    与时间嵌入相加后作为每个 adaLN 块的调制信号。
    """

    def __init__(self, dim, depth, d_state, time_dim=128, cond_dim=None):
        super().__init__()
        self.dim = dim
        self.time_embed = TimeEmbed(time_dim)
        self.cond_proj = B.nn.Linear(cond_dim, time_dim) if cond_dim else None
        self.in_proj = B.nn.Linear(dim, dim)
        self.layers = B.nn.ModuleList([
            AdaLNBiSSMBlock(dim, d_state, time_dim) for _ in range(depth)
        ])
        self.out_proj = B.nn.Linear(dim, dim)
        # 零初始化输出：初始速度=0，训练更稳（等价于先学恒等）
        B.nn.init.zeros_(self.out_proj.weight)
        B.nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t, t, cond=None):
        t_emb = self.time_embed(t)             # [B, time_dim]
        if cond is not None:
            t_emb = t_emb + self.cond_proj(cond)
        h = self.in_proj(z_t)
        for blk in self.layers:
            h = blk(h, t_emb)
        return self.out_proj(h)                # [B, N, dim] 速度场


def encode_text(vocab, text, max_seq):
    """中文文本 -> (ids, mask)，固定长度 max_seq，超长截断保留 EOS。"""
    ids = [SOS] + [t for t in vocab.encode(text) if 0 < t < vocab.vocab_size] + [EOS]
    if len(ids) > max_seq:
        ids = ids[:max_seq - 1] + [EOS]
    L = len(ids)
    ids = ids + [PAD] * (max_seq - L)
    mask = [1.0] * L + [0.0] * (max_seq - L)
    return ids, mask


@B.torch.no_grad()
def sample_image(flow, photon, text_enc, vocab, prompt, z_mean, z_std,
                 max_seq=96, n_steps=20, device="cpu", seed=None):
    """从噪声 + 文本条件采样生成图像：z0 -> Euler 积分 -> Photon.decode。

    返回 [C, H, W] numpy（[0,1]）。
    """
    if seed is not None:
        B.torch.manual_seed(seed)
    flow.eval()
    photon.eval()
    text_enc.eval()

    ids, mask = encode_text(vocab, prompt, max_seq)
    ids_t = B.torch.tensor([ids], dtype=B.torch.long, device=device)
    mask_t = B.torch.tensor([mask], dtype=B.torch.float, device=device)
    cond = text_enc(ids_t, mask_t)             # [1, dim]

    n_tokens = photon.n_patches
    dim = flow.dim
    z = B.torch.randn(1, n_tokens, dim, device=device)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = B.torch.tensor([i * dt], device=device)
        v = flow(z, t, cond)                   # [1, N, dim]
        z = z + v * dt
    z1 = z * z_std + z_mean                    # 反归一化
    x = photon.decode(z1)[0].cpu().numpy()     # [C, H, W]
    return x


if __name__ == "__main__":
    # 自检：形状 + 梯度 + 采样闭环
    from .photon import NucleusPhoton
    from ..text.vocab import ChineseVocab

    photon = NucleusPhoton(img_size=64, patch_size=8, dim=64, depth=3, d_state=16)
    text_enc = TextEncoder(vocab_size=512, dim=64, depth=2, d_state=16)
    flow = PhotonFlowMatcher(dim=64, depth=3, d_state=16, time_dim=64, cond_dim=64)

    x = B.torch.randn(2, 3, 64, 64)
    z1 = photon.encode(x)
    print("latent:", tuple(z1.shape), "n_patches:", photon.n_patches)

    ids = B.torch.randint(4, 512, (2, 8))
    mask = B.torch.ones(2, 8)
    cond = text_enc(ids, mask)
    print("text cond:", tuple(cond.shape))

    z0 = B.torch.randn_like(z1)
    t = B.torch.rand(2)
    z_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
    v = flow(z_t, t, cond)
    print("velocity:", tuple(v.shape))
    loss = B.F.mse_loss(v, z1 - z0)
    loss.backward()
    assert flow.out_proj.weight.grad is not None, "梯度未回传"
    print(f"PhotonFlowMatcher 自检通过：速度场形状正确、梯度可回传（loss={loss.item():.4f}）")

    # 采样闭环（无条件 z_mean/z_std 用单位）
    vocab = ChineseVocab(512)
    img = sample_image(flow, photon, text_enc, vocab, "一只猫", z_mean=0.0, z_std=1.0,
                       n_steps=2, device="cpu", seed=0)
    print("采样生成图像:", tuple(img.shape))
