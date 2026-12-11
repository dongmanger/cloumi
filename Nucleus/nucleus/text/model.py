"""参数高效语言模型组装（第一步：线性注意力骨干）。"""
from . import backend as B
from .nn import LinearAttention


class LinearAttentionBlock(B.nn.Module):
    """线性注意力 + FFN 残差块。"""

    def __init__(self, embed, num_heads, ffn_dim, dropout):
        super().__init__()
        self.ln1 = B.nn.LayerNorm(embed)
        self.attn = LinearAttention(embed, num_heads)
        self.ln2 = B.nn.LayerNorm(embed)
        self.ffn_up = B.nn.Linear(embed, ffn_dim)
        self.ffn_down = B.nn.Linear(ffn_dim, embed)
        self.dropout = B.nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn_down(B.F.gelu(self.ffn_up(self.ln2(x)))))
        return x


class LinearAttentionLM(B.nn.Module):
    """参数高效 decoder-only 语言模型（第一步：线性注意力骨干）。"""

    def __init__(self, vocab_size, embed, num_heads, ffn_dim, num_layers, max_seq, dropout):
        super().__init__()
        self.max_seq = max_seq
        self.tok_emb = B.nn.Embedding(vocab_size, embed)
        self.pos_emb = B.nn.Embedding(max_seq, embed)
        self.layers = B.nn.ModuleList([
            LinearAttentionBlock(embed, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.ln_final = B.nn.LayerNorm(embed)
        # 权重绑定：输出头复用输入嵌入权重，省 vocab×embed 参数

        self._init_weights(num_layers)

    def _init_weights(self, num_layers):
        std = 0.02
        B.nn.init.normal_(self.tok_emb.weight, std=std)
        B.nn.init.normal_(self.pos_emb.weight, std=std)
        for blk in self.layers:
            s = std / (2 * num_layers) ** 0.5
            B.nn.init.normal_(blk.attn.q_proj.weight, std=s)
            B.nn.init.normal_(blk.attn.k_proj.weight, std=s)
            B.nn.init.normal_(blk.attn.v_proj.weight, std=s)
            B.nn.init.normal_(blk.attn.out_proj.weight, std=s)
            B.nn.init.normal_(blk.ffn_up.weight, std=std)
            B.nn.init.normal_(blk.ffn_down.weight, std=std)

    def forward(self, x):
        B_, T = x.shape
        pos = B.torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for blk in self.layers:
            h = blk(h)
        h = self.ln_final(h)
        return B.F.linear(h, self.tok_emb.weight)  # 权重绑定
