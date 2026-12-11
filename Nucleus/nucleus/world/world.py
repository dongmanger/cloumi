"""NucleusWorld（世界模型）：JEPA 式 latent 预测 + SIGReg 防坍缩（POC 2）。

对照 LeWM（LeWorldModel, LeCun 团队 2026），但把「纯注意力部件」换成 Cloumi 的 SSM：

    o_hist ──► NucleusLens ──► projector ──► z_hist（T 帧 latent）
    a_hist ──► ActionEmbedder ──► act_emb（动作条件）
    z_hist, act_emb ──► SSMPredictor（加性动作外推 + Δ/B/C 注入）──► pred_proj ──► ẑ_next
    loss = MSE(ẑ_next, z_target) + λ·SIGReg(z)

关键设计（自主，非照搬 LeWM）：
- **encoder 用 NucleusLens（双向 SSM）**：空间双向对单帧图像无害，O(N) 显存；
- **predictor 用因果 SSM（MambaSSM）**：时间维必须因果，Mamba 的 Δ/B/C 本就是
  「输入依赖状态转移」，天然是 world model 的 dynamics 层；
- **action conditioning 用方案 C（加性外推 + Δ/B/C 注入）**：action embedding 经
  act_proj 投影成「latent 位移」，做 z + act_shift 的加性外推（动作增益 O(1)），
  再叠加 Δ/B/C 注入做因果精修。对照实验发现：纯 AdaLN（方案 A，照搬 LeWM）真实/
  零动作误差比仅 0.89，纯 Δ/B/C 注入（方案 B）动作信息被 SSM 衰减动力学吞掉
  （敏感度仅 3.8%），都增益不足；加性外推直接对应「位置 + 位移 = 下一位置」。

POC 1 已验证「Lens 编码 + latent 预测 + SIGReg」不坍缩；POC 2 在此上加动作条件，
换成 Cloumi 的 SSM 特有条件注入方式。
"""
from ..text import backend as B
from ..text.scan import associative_scan
from ..multimodal.lens import NucleusLens


class MLP(B.nn.Module):
    """latent 投影 MLP（projector / pred_proj）：Linear → LayerNorm → SiLU → Linear。

    用 LayerNorm（逐样本归一化）而非 BatchNorm1d：BatchNorm 是跨样本归一化，会破坏
    encode 输出的「跨样本绝对差异」（位置信息），且在 train/eval 下用不同统计量
    （batch 统计量 vs running stats），导致 eval 时 encode 位置敏感度丢失 53 倍
    （见 _diag_bn.py）。LayerNorm 逐样本归一化、train/eval 完全一致，保留跨样本差异。

    防坍缩完全交给 SIGReg（已按 LeWM 校准：knots=17、乘样本数 B、λ=0.09）。之前
    POC 1 用 LayerNorm 坍缩的根因是 SIGReg 漏乘样本数 n 导致正则太弱，现已修正，
    故无需再靠 BatchNorm 锁 std。
    """

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or (dim * 4)
        self.net = B.nn.Sequential(
            B.nn.Linear(dim, hidden),
            B.nn.LayerNorm(hidden),
            B.nn.SiLU(),
            B.nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class ActionEmbedder(B.nn.Module):
    """动作编码器：action [B,T,A] → act_emb [B,T,embed]（Conv1d 平滑 + MLP）。

    与 LeWM 的 Embedder 一致：动作必须投影到与 latent 同维，才能作为条件注入。
    """

    def __init__(self, action_dim, embed, mlp_scale=4):
        super().__init__()
        self.conv = B.nn.Conv1d(action_dim, embed, kernel_size=1)
        self.mlp = B.nn.Sequential(
            B.nn.Linear(embed, mlp_scale * embed),
            B.nn.SiLU(),
            B.nn.Linear(mlp_scale * embed, embed),
        )

    def forward(self, a):
        # a: [B, T, A]
        x = a.transpose(1, 2)          # [B, A, T]
        x = self.conv(x)               # [B, embed, T]
        x = x.transpose(1, 2)          # [B, T, embed]
        return self.mlp(x)


class ConditionalMambaSSM(B.nn.Module):
    """动作条件选择性 SSM（方案 B，SSM 独有的条件注入方式）。

    把 action 直接加到 MambaSSM 的 Δ/B/C 投影上，语义上「action 决定状态怎么演化」：
        dt = softplus(dt_proj(Δ分量))    # 转移速率（恒正）
        B  = x 的 B 分量 + a 的 B 分量   # 输入增益
        C  = x 的 C 分量 + a 的 C 分量   # 输出读取

    相比 AdaLN（方案 A）用乘性 (shift, scale, gate) 调制整块输出，这里是**加性**地
    作用在状态转移参数本身，动作对预测的增益更直接、更强。LeWM 的纯注意力做不出。
    """

    def __init__(self, d_inner, d_state, cond_dim):
        super().__init__()
        self.d_state = d_state
        self.x_proj = B.nn.Linear(d_inner, d_state * 2 + d_inner, bias=False)
        self.cond_proj = B.nn.Linear(cond_dim, d_state * 2 + d_inner, bias=False)
        self.dt_proj = B.nn.Linear(d_inner, d_inner, bias=True)
        A = B.torch.arange(1, d_state + 1, dtype=B.torch.float32).repeat(d_inner, 1)
        self.A_log = B.nn.Parameter(B.torch.log(A))
        self.D = B.nn.Parameter(B.torch.ones(d_inner))

    def forward(self, x, c):
        # x: [B, T, d_inner]，c: [B, T, cond_dim]
        B_, T, D = x.shape
        N = self.d_state
        xz = self.x_proj(x) + self.cond_proj(c)      # [B, T, 2N+D] 动作注入 Δ/B/C
        Bv = xz[:, :, :N]
        Cv = xz[:, :, N:2 * N]
        dt = B.F.softplus(self.dt_proj(xz[:, :, 2 * N:]))
        A = -B.torch.exp(self.A_log)                 # [D, N] 负值 → 稳定衰减
        A_bar = B.torch.exp(dt.unsqueeze(-1) * A)    # [B, T, D, N]
        bx = (dt.unsqueeze(-1) * Bv.unsqueeze(2)) * x.unsqueeze(-1)
        h = associative_scan(A_bar, bx)              # [B, T, D, N]
        y = B.torch.einsum("btn,btdn->btd", Cv, h) + self.D * x
        return y


class ConditionalSSM(B.nn.Module):
    """条件 SSM 块（方案 B）：action 直接注入 MambaSSM 的 Δ/B/C。

    单个因果 SSM 分支（in_proj + conv + SiLU + ConditionalMambaSSM + z 门控 +
    out_proj），action 条件经 ConditionalMambaSSM 注入状态转移参数，不做整块 AdaLN
    调制（那是 Transformer 的条件方式，在 SSM 里增益不足）。
    """

    def __init__(self, dim, d_state, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        d_inner = int(expand * dim)
        self.d_inner = d_inner
        self.d_conv = d_conv
        self.norm = B.nn.LayerNorm(dim, elementwise_affine=False)
        self.in_proj = B.nn.Linear(dim, 2 * d_inner, bias=False)
        self.conv1d = B.nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, bias=False)
        self.ssm = ConditionalMambaSSM(d_inner, d_state, cond_dim=dim)
        self.out_proj = B.nn.Linear(d_inner, dim, bias=False)
        self.dropout = B.nn.Dropout(dropout)

    def forward(self, x, c):
        # x: [B, T, dim]，c: [B, T, dim]（action embedding）
        h = self.norm(x)
        xz = self.in_proj(h)                       # [B, T, 2*d_inner]
        h, z = xz.chunk(2, dim=-1)                 # 各 [B, T, d_inner]
        h = h.transpose(1, 2)                      # [B, d_inner, T]
        h = B.F.pad(h, (self.d_conv - 1, 0))       # 仅左侧 pad，保证因果
        h = self.conv1d(h)                         # [B, d_inner, T]
        h = h.transpose(1, 2)                      # [B, T, d_inner]
        h = B.F.silu(h)
        y = self.ssm(h, c)                         # 动作注入 Δ/B/C
        y = y * B.F.silu(z)
        y = self.out_proj(y)
        return x + self.dropout(y)


class SSMPredictor(B.nn.Module):
    """时间因果 SSM 动力学预测器：多层 ConditionalSSM + 最终 norm。

    输入历史 latent 序列 z_hist [B,T,embed] 与动作条件 act_emb [B,T,embed]，
    输出每个位置预测的下一步 latent [B,T,embed]（位置 i 只看 ≤i，因果）。
    """

    def __init__(self, dim, d_state=16, depth=4, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.layers = B.nn.ModuleList([
            ConditionalSSM(dim, d_state, d_conv, expand, dropout) for _ in range(depth)
        ])
        self.norm = B.nn.LayerNorm(dim)

    def forward(self, z, act_emb):
        for layer in self.layers:
            z = layer(z, act_emb)
        return self.norm(z)


class NucleusWorld(B.nn.Module):
    """NucleusWorld：视觉编码器 + 动作条件 SSM 动力学预测器（POC 2）。

    encode:     图像 [B,C,H,W] -> z [B,embed]（NucleusLens CLS → projector）
    encode_seq: 历史帧 [B,T,C,H,W] -> z_hist [B,T,embed]
    predict:    (z_hist, a_hist) -> ẑ_next 序列 [B,T,embed]
    forward:    (x_hist, a_hist, x_next) -> (z_hist, z_target, ẑ_next)
    """

    def __init__(self, img_size=64, patch_size=8, in_channels=3, embed=192,
                 depth=4, d_state=16, action_dim=2,
                 pred_depth=4, pred_d_conv=4, pred_expand=2, pred_dropout=0.0,
                 proj_hidden=None):
        super().__init__()
        self.encoder = NucleusLens(img_size=img_size, patch_size=patch_size,
                                   in_channels=in_channels, embed=embed,
                                   depth=depth, d_state=d_state)
        self.projector = MLP(embed, proj_hidden)
        self.action_encoder = ActionEmbedder(action_dim, embed)
        self.act_proj = B.nn.Linear(embed, embed)
        B.nn.init.normal_(self.act_proj.weight, std=0.02)
        B.nn.init.zeros_(self.act_proj.bias)
        self.predictor = SSMPredictor(embed, d_state=d_state, depth=pred_depth,
                                      d_conv=pred_d_conv, expand=pred_expand,
                                      dropout=pred_dropout)
        self.pred_proj = MLP(embed, proj_hidden)
        self.embed = embed

    def encode(self, x):
        cls = self.encoder(x)[:, 0]        # [B, 1+N, embed] -> [B, embed]（取 CLS）
        return self.projector(cls)

    def encode_seq(self, x):
        # x: [B, T, C, H, W] -> z [B, T, embed]
        B_, T = x.shape[:2]
        flat = x.reshape(B_ * T, *x.shape[2:])
        z = self.encode(flat)              # [B*T, embed]
        return z.reshape(B_, T, -1)

    def predict(self, z_hist, a_hist):
        act_emb = self.action_encoder(a_hist)             # [B, T, embed]
        act_shift = self.act_proj(act_emb)                # [B, T, embed] 动作的 latent 位移
        # 方案 C：加性外推——当前位置 + 动作位移 ≈ 下一位置（动作增益 O(1)）。
        # 再交给因果 SSM 精修（Δ/B/C 仍注入动作，处理多步依赖与噪声平滑）。
        z_input = z_hist + act_shift
        out = self.predictor(z_input, act_emb)            # [B, T, dim]
        B_, T, D = out.shape
        out = self.pred_proj(out.reshape(B_ * T, D)).reshape(B_, T, D)  # BatchNorm 需 2D
        return out

    def rollout(self, ctx_obs, ctx_act, action_seq):
        """CEM 规划的 latent 滚动：自回归预测 action_seq 步后的 latent。

        ctx_obs:   [B, T, C, H, W] context 观测（T 帧，对应 x_0..x_{T-1}）
        ctx_act:   [B, T-1, A] 历史动作（a_0..a_{T-2}，a_i 是 x_i→x_{i+1} 的动作）
        action_seq:[B, S, A] 待规划动作（a_{T-1}..a_{T+S-2}）
        返回: z_final [B, embed]（预测的 z_{T+S-1}，即 S 步后的 latent）

        语义：每一步取「最后 T 帧 latent + 最后 T 步动作」喂 predict，取最后位置
        （预测下一帧）追加到 z_seq，滑动窗口前进 1 步。对齐 LeWM 的 history=3 滚动。
        """
        z_seq = self.encode_seq(ctx_obs)                       # [B, T, embed]
        a_all = B.torch.cat([ctx_act, action_seq], dim=1)      # [B, T-1+S, A]
        T = z_seq.shape[1]
        S = action_seq.shape[1]
        for t in range(S):
            z_hist = z_seq[:, t:t + T]                         # [B, T, embed]
            a_hist = a_all[:, t:t + T]                         # [B, T, A]
            z_next = self.predict(z_hist, a_hist)[:, -1:]      # [B, 1, embed] 下一帧
            z_seq = B.torch.cat([z_seq, z_next], dim=1)
        return z_seq[:, -1]                                    # [B, embed]

    def forward(self, x_hist, a_hist, x_next):
        # x_hist: [B, T, C, H, W] 历史帧（T 帧），a_hist: [B, T, A]，x_next: [B, C, H, W]
        z_hist = self.encode_seq(x_hist)   # [B, T, embed]
        z_next = self.encode(x_next)       # [B, embed]
        z_hat = self.predict(z_hist, a_hist)  # [B, T, embed]，位置 i 预测 z_{i+1}
        # 目标：每个历史位置对应的下一帧 latent = [z_1, ..., z_{T-1}, z_next]
        z_target = B.torch.cat([z_hist[:, 1:], z_next.unsqueeze(1)], dim=1)
        return z_hist, z_target, z_hat


def sigreg(z, n_proj=1024, knots=17, t_max=3.0):
    """SIGReg：Sketched Isotropic Gaussian Regularization（防表征坍缩）。

    强制 z 的 batch 分布逼近各向同性标准高斯 N(0, I)，从而排除「常数映射」这个
    平凡解。做法（LeJEPA / LeWM）：
      1. 把 D 维 latent 投影到 K 个随机单位方向（Cramér–Wold 定理：随机向量的分布
         由它所有 1D 投影决定，抽查 K 个方向足够）；
      2. 对每个投影做 Epps–Pulley 单变量正态性检验：比较经验特征函数与标准正态
         特征函数 e^{-t²/2} 的平方距离，在 t∈[0,t_max] 上按高斯权重做梯形积分；
      3. 对 K 个方向取平均，最后乘样本数 n（Epps–Pulley 统计量的完整形式）。

    z: [B, D]
    返回：非负标量（z ~ N(0,I) 时趋近 0；z 为常数/坍缩时显著为正）。

    校准（对齐 LeWM 官方）：knots=17（Epps–Pulley 对频率点数不敏感，17 足够），
    并乘样本数 B。因统计量已含 n 因子，下游 λ 应取 ~0.09 而非 1.0。
    """
    B_, D = z.shape
    device = z.device
    # 1) 随机单位投影方向（每次调用重采样，stochastic sketch）
    p = B.torch.randn(n_proj, D, device=device) / (D ** 0.5)
    p = p / p.norm(dim=1, keepdim=True)
    y = z @ p.T                                       # [B, n_proj]
    # 2) 频率网格 + 高斯权重
    t = B.torch.linspace(0.0, t_max, knots, device=device)   # [knots]
    w = B.torch.exp(-t ** 2 / 2)                               # [knots]
    # 3) Epps–Pulley 统计量（对每个方向、每个频率）
    arg = t[:, None, None] * y[None, :, :]            # [knots, B, n_proj]
    c = B.torch.cos(arg).mean(dim=1)                  # [knots, n_proj]
    s = B.torch.sin(arg).mean(dim=1)                  # [knots, n_proj]
    target = B.torch.exp(-t ** 2 / 2)                 # [knots]
    r = (c - target[:, None]) ** 2 + s ** 2           # [knots, n_proj]
    # 4) 高斯权重梯形积分 + 方向平均 + 乘样本数
    integrand = r * w[:, None]                        # [knots, n_proj]
    dt = t_max / (knots - 1)
    trap = (integrand[0] + integrand[-1]) / 2 + integrand[1:-1].sum(dim=0)  # [n_proj]
    return (trap * dt).mean() * B_                    # ×n：Epps–Pulley 完整统计量


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # 自检 1：forward 形状 + 梯度流动（含动作条件）
    world = NucleusWorld(img_size=64, patch_size=8, embed=96, depth=3, d_state=16,
                         action_dim=2, pred_depth=2)
    n = count_params(world)
    T = 3
    x_hist = B.torch.randn(2, T, 3, 64, 64)
    a_hist = B.torch.randn(2, T, 2)
    x_next = B.torch.randn(2, 3, 64, 64)
    z_hist, z_target, z_hat = world(x_hist, a_hist, x_next)
    print(f"历史 {tuple(z_hist.shape)} -> 目标 {tuple(z_target.shape)} / 预测 {tuple(z_hat.shape)}")
    print(f"参数量: {n:,}")
    assert z_hist.shape == (2, T, 96) and z_hat.shape == (2, T, 96)
    # SIGReg 约束所有观测 latent（历史 + 目标，防 encoder 坍缩）
    z_all = B.torch.cat([z_hist.reshape(-1, 96), z_target.reshape(-1, 96)], dim=0)
    loss = B.F.mse_loss(z_hat, z_target) + sigreg(z_all, n_proj=128, knots=32)
    loss.backward()
    g = world.encoder.cls_token.grad
    assert g is not None and g.abs().sum() > 0, "梯度未回传"
    print("NucleusWorld（POC 2 动作条件版）自检通过：形状正确、梯度可回传。")

    # 自检 2：SIGReg 区分度（防坍缩有效性）
    z_gauss = B.torch.randn(128, 16)
    z_collapse = B.torch.ones(128, 16)
    g = sigreg(z_gauss, n_proj=256, knots=32).item()
    c = sigreg(z_collapse, n_proj=256, knots=32).item()
    print(f"SIGReg(标准高斯)={g:.4f}  SIGReg(常数坍缩)={c:.4f}")
    assert c > g, "SIGReg 未能区分高斯与坍缩分布"
    print("SIGReg 自检通过：能正确惩罚坍缩分布。")
