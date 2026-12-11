"""RWKV 骨干（参数高效：time-mixing + channel-mixing，无 KV cache）。

相比线性注意力，RWKV 额外引入可学习的"时间衰减"（time-decay），
让每个通道按指数衰减记忆历史，位置信息由衰减本身编码，因此无需位置嵌入。
状态 s/z 是 O(embed) 的向量（channel-wise），内存与序列长度无关。
"""
from . import backend as B
from .scan import associative_scan


class RWKVTimeMix(B.nn.Module):
    """time-mixing：通道级线性递归 + 时间衰减。"""

    def __init__(self, embed):
        super().__init__()
        self.r_proj = B.nn.Linear(embed, embed)
        self.k_proj = B.nn.Linear(embed, embed)
        self.v_proj = B.nn.Linear(embed, embed)
        self.out_proj = B.nn.Linear(embed, embed)
        self.time_decay = B.nn.Parameter(B.torch.zeros(embed))
        self.time_first = B.nn.Parameter(B.torch.zeros(embed))

    def forward(self, x):
        B_, T, C = x.shape
        r = B.torch.sigmoid(self.r_proj(x))
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 标准 RWKV 有界衰减：w = exp(-exp(time_decay)) ∈ (0,1)，保证状态稳定
        w = B.torch.exp(-B.torch.exp(self.time_decay))   # [C]
        u = self.time_first                              # [C]

        kv = k * v                                       # [B,T,C]
        decay = w.view(1, 1, C).expand(B_, T, C)
        s = associative_scan(decay, kv)                  # s_t = Σ_{i≤t} w^{t-i}·(k_i·v_i)
        o = r * (s + u * kv)
        return self.out_proj(o)


class RWKVChannelMix(B.nn.Module):
    """channel-mixing：squared-ReLU 门控前馈。"""

    def __init__(self, embed):
        super().__init__()
        self.r_proj = B.nn.Linear(embed, embed)
        self.k_proj = B.nn.Linear(embed, embed)
        self.v_proj = B.nn.Linear(embed, embed)

    def forward(self, x):
        r = B.torch.sigmoid(self.r_proj(x))
        k = self.k_proj(x)
        v = self.v_proj(x)
        return r * (v * B.F.relu(k) ** 2)


class RWKVBlock(B.nn.Module):
    """RWKV 残差块：time-mixing + channel-mixing。"""

    def __init__(self, embed, dropout):
        super().__init__()
        self.ln1 = B.nn.LayerNorm(embed)
        self.tm = RWKVTimeMix(embed)
        self.ln2 = B.nn.LayerNorm(embed)
        self.cm = RWKVChannelMix(embed)
        self.dropout = B.nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.tm(self.ln1(x)))
        x = x + self.dropout(self.cm(self.ln2(x)))
        return x


class RWKVLM(B.nn.Module):
    """RWKV 语言模型（无位置编码 + 权重绑定）。"""

    def __init__(self, vocab_size, embed, num_layers, max_seq, dropout):
        super().__init__()
        self.max_seq = max_seq
        self.tok_emb = B.nn.Embedding(vocab_size, embed)
        self.layers = B.nn.ModuleList([
            RWKVBlock(embed, dropout) for _ in range(num_layers)
        ])
        self.ln_final = B.nn.LayerNorm(embed)
        self._init_weights(num_layers)

    def _init_weights(self, num_layers):
        std = 0.02
        B.nn.init.normal_(self.tok_emb.weight, std=std)
        for blk in self.layers:
            s = std / (2 * num_layers) ** 0.5
            for proj in (blk.tm.r_proj, blk.tm.k_proj, blk.tm.v_proj, blk.tm.out_proj,
                         blk.cm.r_proj, blk.cm.k_proj, blk.cm.v_proj):
                B.nn.init.normal_(proj.weight, std=s)

    def forward(self, x):
        h = self.tok_emb(x)   # RWKV 无需位置编码，time-decay 自带位置信息
        for blk in self.layers:
            h = blk(h)
        h = self.ln_final(h)
        return B.F.linear(h, self.tok_emb.weight)  # 权重绑定
