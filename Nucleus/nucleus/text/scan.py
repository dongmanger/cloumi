"""一阶线性递归的并行扫描原语（Hillis-Steele 倍增）。

把 s_t = decay_t·s_{t-1} + x_t 这类串行递归向量化，去掉 Python 逐 token 循环。
相比 log-space 前缀和（分块 scan），这里只乘正衰减（decay ∈ (0,1]），不引入
exp 下溢/上溢，因此对任意小的 decay 都精确（仅受 fp 舍入影响）。RWKV / Mamba 共用。
"""
from . import backend as B


def associative_scan(decay, x):
    """并行关联扫描：s_t = Σ_{i≤t} (Π_{i<j≤t} decay_j)·x_i。

    decay, x: [B,T,...]（... 为任意通道维度，逐元素衰减），返回 s: [B,T,...]。
    对位置依赖的 decay（如 Mamba 的 A_bar）同样适用。
    """
    a = decay.clone()
    b = x.clone()
    T = x.shape[1]
    d = 1
    while d < T:
        a_new = a.clone()
        b_new = b.clone()
        # ⊕：(a_L,b_L) ⊕ (a_R,b_R) = (a_R·a_L, a_R·b_L + b_R)；L 较早（先作用），R 较晚（后作用）
        a_new[:, d:] = a[:, d:] * a[:, :-d]
        b_new[:, d:] = a[:, d:] * b[:, :-d] + b[:, d:]
        a, b = a_new, b_new
        d *= 2
    return b
