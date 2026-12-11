"""Mamba / SSM 骨干（第三步：选择性状态空间模型）。

相比 RWKV 的固定时间衰减，Mamba 的"选择性"让状态更新参数（Δ/B/C）依赖输入：
模型可以根据当前 token 动态决定"记什么、忘什么"，对精确召回更有优势。

关键点：
- 连续 SSM:  h' = A h + B x,  y = C h + D x
- 离散化(ZOH/Euler):  A_bar = exp(Δ·A),  B_bar = Δ·B
- 递归:  h_t = A_bar_t ⊙ h_{t-1} + B_bar_t ⊙ x_t,  y_t = C_t·h_t + D·x_t
- 状态 h 是 O(d_inner × d_state) 的向量，内存与序列长度无关（无 KV cache）。
- 串行递归是朴素实现（正确优先），后续底层升级时可并行化（选择性扫描 / 分块）。
"""
from . import backend as B
from .scan import associative_scan


class MambaSSM(B.nn.Module):
    """选择性状态空间（S6）：Δ/B/C 均为输入 x 的函数。"""

    def __init__(self, d_inner, d_state):
        super().__init__()
        self.d_state = d_state
        # 一次性投影出 B, C, dt 三部分
        self.x_proj = B.nn.Linear(d_inner, d_state * 2 + d_inner, bias=False)
        self.dt_proj = B.nn.Linear(d_inner, d_inner, bias=True)
        # A 用 log 形式存储，取负保证 A_bar = exp(Δ·A) ∈ (0,1)，状态稳定。
        # S4D-real 初始化：A = 1..d_state（不同状态通道有不同记忆长度，1 步到 d_state 步）。
        # 若全 0，则所有通道 A=-1（最短记忆），长程依赖被指数衰减抹掉（实测有效记忆仅 ~1 步）。
        A = B.torch.arange(1, d_state + 1, dtype=B.torch.float32).repeat(d_inner, 1)
        self.A_log = B.nn.Parameter(B.torch.log(A))
        self.D = B.nn.Parameter(B.torch.ones(d_inner))

    def forward(self, x):
        B_, T, D = x.shape
        N = self.d_state

        xz = self.x_proj(x)                          # [B,T,2N+D]
        Bv = xz[:, :, :N]                            # [B,T,N]
        Cv = xz[:, :, N:2 * N]                       # [B,T,N]
        dt = B.F.softplus(self.dt_proj(xz[:, :, 2 * N:]))   # [B,T,D] 恒正

        A = -B.torch.exp(self.A_log)                 # [D,N] 负值 → 稳定衰减
        A_bar = B.torch.exp(dt.unsqueeze(-1) * A)    # [B,T,D,N]
        # h_t = A_bar_t ⊙ h_{t-1} + B_bar_t ⊙ x_t，用并行关联扫描向量化（O(log T) 而非 O(T)）
        bx = (dt.unsqueeze(-1) * Bv.unsqueeze(2)) * x.unsqueeze(-1)   # B_bar_t·x_t [B,T,D,N]
        h = associative_scan(A_bar, bx)              # [B,T,D,N]
        y = B.torch.einsum("btn,btdn->btd", Cv, h) + self.D * x
        return y


class MambaBlock(B.nn.Module):
    """Mamba 残差块：depthwise 卷积 → SiLU → SSM，z 门控。"""

    def __init__(self, embed, d_state, d_conv, expand, dropout):
        super().__init__()
        d_inner = int(expand * embed)
        self.d_inner = d_inner
        self.d_conv = d_conv
        self.ln = B.nn.LayerNorm(embed)
        self.in_proj = B.nn.Linear(embed, 2 * d_inner, bias=False)
        self.conv1d = B.nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, bias=False)
        self.ssm = MambaSSM(d_inner, d_state)
        self.out_proj = B.nn.Linear(d_inner, embed, bias=False)
        self.dropout = B.nn.Dropout(dropout)

    def forward(self, x):
        res = x
        x = self.ln(x)
        xz = self.in_proj(x)                        # [B,T,2*d_inner]
        x, z = xz.chunk(2, dim=-1)                  # 各 [B,T,d_inner]
        x = x.transpose(1, 2)                       # [B,d_inner,T]
        x = B.F.pad(x, (self.d_conv - 1, 0))        # 仅左侧 pad，保证因果
        x = self.conv1d(x)                          # [B,d_inner,T]
        x = x.transpose(1, 2)                       # [B,T,d_inner]
        x = B.F.silu(x)
        y = self.ssm(x)
        out = y * B.F.silu(z)
        out = self.out_proj(out)
        return res + self.dropout(out)


class MambaLM(B.nn.Module):
    """Mamba 语言模型（无位置编码 + 权重绑定）。"""

    def __init__(self, vocab_size, embed, num_layers, max_seq, dropout,
                 d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.max_seq = max_seq
        self.tok_emb = B.nn.Embedding(vocab_size, embed)
        self.layers = B.nn.ModuleList([
            MambaBlock(embed, d_state, d_conv, expand, dropout)
            for _ in range(num_layers)
        ])
        self.ln_final = B.nn.LayerNorm(embed)
        self._init_weights(num_layers)

    def _init_weights(self, num_layers):
        std = 0.02
        B.nn.init.normal_(self.tok_emb.weight, std=std)
        for blk in self.layers:
            s = std / (2 * num_layers) ** 0.5
            B.nn.init.normal_(blk.in_proj.weight, std=s)
            B.nn.init.normal_(blk.conv1d.weight, std=s)
            B.nn.init.normal_(blk.ssm.x_proj.weight, std=s)
            B.nn.init.normal_(blk.ssm.dt_proj.weight, std=s)
            B.nn.init.normal_(blk.out_proj.weight, std=s)

    def forward(self, x):
        h = self.tok_emb(x)   # Mamba/SSM 无需位置编码
        for blk in self.layers:
            h = blk(h)
        h = self.ln_final(h)
        return B.F.linear(h, self.tok_emb.weight)  # 权重绑定
