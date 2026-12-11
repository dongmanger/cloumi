"""参数高效神经网络层。

第一步：线性注意力（Linear Attention）。

用可分离核 φ(x) = elu(x) + 1 替代 softmax：
    Attention = φ(Q) (φ(K)^T V) / (φ(Q) φ(K)^T 1)

复杂度从 O(T^2) 降到 O(T·d^2)，且无需存储注意力矩阵 / KV cache；
推理时只维护固定大小的状态 S（O(d^2)），内存与序列长度无关。
"""
from . import backend as B


class LinearAttention(B.nn.Module):
    """因果线性注意力（decoder-only）。"""

    def __init__(self, embed, num_heads):
        super().__init__()
        assert embed % num_heads == 0, "embed 必须能被 num_heads 整除"
        self.n_heads = num_heads
        self.head_dim = embed // num_heads
        self.q_proj = B.nn.Linear(embed, embed, bias=False)
        self.k_proj = B.nn.Linear(embed, embed, bias=False)
        self.v_proj = B.nn.Linear(embed, embed, bias=False)
        self.out_proj = B.nn.Linear(embed, embed, bias=False)

    def forward(self, x):
        B_, T, E = x.shape
        H, D = self.n_heads, self.head_dim

        q = self.q_proj(x).view(B_, T, H, D)
        k = self.k_proj(x).view(B_, T, H, D)
        v = self.v_proj(x).view(B_, T, H, D)

        # 非负核函数，保证因果归一化稳定
        q = B.F.elu(q) + 1.0
        k = B.F.elu(k) + 1.0

        # 因果状态累积：S_t = sum_{s<=t} k_s ⊗ v_s
        kv = B.torch.einsum("bthd,bthe->bthde", k, v)   # [B,T,H,D,D]
        S = B.torch.cumsum(kv, dim=1)
        z = B.torch.cumsum(k, dim=1)                     # [B,T,H,D]

        num = B.torch.einsum("bthd,bthde->bthe", q, S)   # [B,T,H,D]
        den = B.torch.einsum("bthd,bthd->bth", q, z)     # [B,T,H]

        out = num / (den.unsqueeze(-1) + 1e-6)
        out = out.reshape(B_, T, E)
        return self.out_proj(out)