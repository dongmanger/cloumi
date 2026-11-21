"""Helix 骨干：Nucleus 自研融合架构（第四步）。

设计目标：取线性注意力 / RWKV / Mamba 三者之长，补三者之短。

核心机制（一个残差块内双通路）：
1. 全局通路 —— 多尺度选择性状态空间（SSM）：
   - Δ/B/C 输入依赖（继承 Mamba 的"选择性"）；
   - A 用 scalar×identity（继承 Mamba-2 的 SSD 简化，参数近乎归零，且为后续
     分块并行/矩阵化铺路），再按通道分组到多个时间尺度（快/慢衰减），
     弥补单一状态对长程+短程同时建模的不足；
   - 状态 h 是 O(d_inner × d_state) 固定向量，内存与序列长度无关（无 KV cache）。

2. 局部通路 —— 滑动窗口精确 softmax 注意力：
   - 只对最近 window 个 token 做因果 softmax，恢复三者在"短程精确召回"上的短板；
   - 这里先用矩阵 mask 的朴素实现（正确优先），后续可优化为真正的 O(T·window)。

3. 门控融合：out = (y_global + y_local) * silu(z)，z 来自输入投影。

相比 Mamba 的关键差异：
- A 从 [d_inner, d_state] 对角矩阵退化为"每尺度一个标量"（scalar×I），
  选择性体现在标量 + Δ 上，参数与计算大幅下降；
- 额外引入局部窗口注意力补精确召回；
- 全局 SSM 去掉 depthwise 卷积（短程交互交给窗口注意力承担）。

串行递归为朴素实现（正确优先），后续底层升级时并行化（分块 / 选择性扫描）。
"""
import os
import time
import warnings

from . import backend as B
from .msm import MSM
from .neuromod import NeuromodScale, token_novelty
from .ssm_fused import has_cuda_fastpath as ssm_cuda_fastpath, ssm_fused
from .window_attn_fused import has_cuda_fastpath as window_cuda_fastpath
from .window_attn_fused import window_attn_fused


def _rope_embed(positions, head_dim, theta=10000.0, device=None, dtype=None):
    """RoPE 旋转位置编码表：返回 (cos, sin)，各 [L, head_dim//2]。

    positions: [L] 绝对位置（整数 tensor）
    head_dim: 每个 attention head 的维度（须为偶数）
    频率按 theta^(2i/head_dim) 生成（RoFormer 式），旋转时前/后半段共享同一频率，
    故 cos/sin 只保留 head_dim//2 维。
    """
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (B.torch.arange(0, head_dim, 2, device=device,
                                               dtype=B.torch.float32) / head_dim))
    freqs = B.torch.outer(positions.to(B.torch.float32), inv_freq)  # [L, half]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _apply_rotary(x, cos, sin):
    """对最后一维做 RoPE 旋转。x: [..., L, head_dim]，cos/sin: [L, head_dim//2]。"""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return B.torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _hadamard_transform(x):
    """快速 Walsh-Hadamard 变换（Sylvester 构造，O(n log n)）。

    要求最后一维是 2 的幂；返回归一化正交 H @ x（H^T H = I）。
    固定矩阵、无权重读取，专为替代 dense 通道混合设计。
    """
    n = x.shape[-1]
    h = x
    k = 1
    while k < n:
        blocks = h.reshape(*h.shape[:-1], -1, 2 * k)
        a = blocks[..., :k]
        b = blocks[..., k:]
        h = B.torch.cat([a + b, a - b], dim=-1).reshape(*x.shape)
        k *= 2
    return h / (n ** 0.5)


class HadamardMix(B.nn.Module):
    """Hadamard 通道混合：固定 Walsh-Hadamard 变换 + 可学习对角，替代 dense 投影。

    y = H @ (d ⊙ (H @ x))，两个 H 固定（O(n log n)、零权重），d 可学习（n 参数）。
    相比 dense 的 n² 参数，这里只有 n 参数；初始 d=1 时退化为恒等映射（H 正交）。
    """

    def __init__(self, dim):
        super().__init__()
        assert (dim & (dim - 1)) == 0, f"HadamardMix 要求 dim 是 2 的幂，得到 {dim}"
        self.dim = dim
        self.d = B.nn.Parameter(B.torch.ones(dim))
        self.qat_bits = None

    def forward(self, x):
        d = self.d
        if self.qat_bits:
            d = B.fake_quantize(d, self.qat_bits)
        y = _hadamard_transform(x)
        y = y * d
        return _hadamard_transform(y)


def _ngram_slots(tok, n_slots, n_gram, pad_token=0):
    """把每个位置的 n-gram（token id 组合）做固定多项式哈希映射到 slot。

    返回 [B,T] 的 slot 索引。Engram（加 value 向量）与 EngramDraft（出词表
    logits）共用同一套哈希，保证二者对同一 n-gram 落在同一 slot。
    """
    B_, T = tok.shape
    grams = [tok]
    for k in range(1, n_gram):
        if k < T:
            pad = B.torch.full((B_, k), pad_token, dtype=tok.dtype, device=tok.device)
            grams.append(B.torch.cat([pad, tok[:, :-k]], dim=1))
        else:
            grams.append(B.torch.full((B_, T), pad_token, dtype=tok.dtype, device=tok.device))
    slot = grams[0] % n_slots
    for g in grams[1:]:
        slot = (slot * 131 + g) % n_slots
    return slot


class Engram(B.nn.Module):
    """哈希 n-gram 记忆：把静态知识从权重移到查表（gather，零 matmul FLOPs）。

    对序列每个位置的 n-gram（token id 组合）做固定多项式哈希，映射到 slot，
    gather 一个可学习 value 向量加到残差流。slot 数远小于 n-gram 组合数，
    制造稀疏共享记忆（借鉴 Needle 的 engram）。
    """

    def __init__(self, dim, n_slots=1024, n_gram=2, pad_token=0):
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.n_gram = n_gram
        self.pad_token = pad_token
        self.table = B.nn.Parameter(B.torch.zeros(n_slots, dim))
        self.qat_bits = None
        B.nn.init.normal_(self.table, std=0.02)

    def forward(self, tok):
        table = self.table
        if self.qat_bits:
            table = B.fake_quantize(table, self.qat_bits)
        return table[_ngram_slots(tok, self.n_slots, self.n_gram, self.pad_token)]


class EngramDraft(B.nn.Module):
    """EngramDraft：SilentDash 的草稿模型（n-gram 查表 next-token 预测）。

    与 Engram 同源哈希，但表从 [n_slots, dim] 换成 [n_slots, vocab]，直接出
    next-token logits——纯 gather，零 matmul，作投机采样的极廉价草稿。
    草稿质量（→接受率）由表训练决定；无论草稿多差，SilentDash 的接受/拒绝
    都保证最终输出与主模型一致。
    """

    def __init__(self, vocab_size, n_slots=2048, n_gram=2, pad_token=0):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_slots = n_slots
        self.n_gram = n_gram
        self.pad_token = pad_token
        self.table = B.nn.Parameter(B.torch.zeros(n_slots, vocab_size))
        self.qat_bits = None

    def forward(self, tok):
        table = self.table
        if self.qat_bits:
            table = B.fake_quantize(table, self.qat_bits)
        return table[_ngram_slots(tok, self.n_slots, self.n_gram, self.pad_token)]


def _frozen_state(h, bits=8):
    """FrozenState：把 SSM 递推状态 h 压到低比特，省 MCU 状态访存/带宽。

    对称逐张量量化（STE 直通）：forward 用量化值，backward 梯度直通原值。
    训练时与推理同构，避免训完再量化导致的崩坏。bits>=32 时退化为恒等。
    """
    if bits >= 32:
        return h
    return B.fake_quantize(h, bits)


def _ssm_chunked_scan(x, Bv, Cv, dt, a, Dv, chunk=16, frozen_state=False, state_bits=8,
                      return_state=False, h0=None):
    """分块 scan：块内 log-space 前缀和 + 块间递归，数值稳定（支持任意长 T）。

    块内只累积 chunk 步（cumlog 有界），块间递归用 exp 直接乘（下溢到 0 是正确
    行为），因此不依赖 clamp 硬截断。相比全局 log-space 前缀和，在长序列下不会
    把本该衰减到 0 的状态错误地"冻结"。

    frozen_state=True 时，块间递推状态 h_cur 每步做低比特量化（FrozenState），
    模拟 MCU 端低精度状态访存，训练即校准。

    代数重排（消除 5D 中间张量）：y = Cv·h 的 N 维只在和 Cv 点积时收缩，而 y
    输出只有 D 维，故把 N 的收缩提前，避免 materialize [B,C,L,D,N]：
    - 块内 Cv·h_local → tril(Cv·Bv^T) @ (u·inv)，其中 Cv·Bv^T 是 [L,L]（小）；
    - 块间 Cv·(H·safe_in) → safe_in ⊙ (Cv @ H)。
    与原 5D 版数学严格等价（float64 误差 ~7e-14），但显存降 ~6x、速度升 ~9x。
    """
    B_, T, D = x.shape
    N = Bv.shape[-1]
    L = chunk
    C = (T + L - 1) // L
    pad = C * L - T
    if pad > 0:
        x = B.F.pad(x, (0, 0, 0, pad))
        Bv = B.F.pad(Bv, (0, 0, 0, pad))
        Cv = B.F.pad(Cv, (0, 0, 0, pad))
        dt = B.F.pad(dt, (0, 0, 0, pad))
        # pad 步不衰减也不写入：否则导出的 h_T 会多衰减 pad 次，与逐 token step 不一致
        dt[:, T:, :] = 0.0
    Tp = C * L

    logA = dt * a                                            # [B,Tp,D]
    # 数值保护：logA 是每步衰减对数（exp(logA) 为衰减因子）。A_log 漂移 + dt 偏大
    # 会使 logA 过负，块内前缀和 cum_in 累积到极负后 inv_in=exp(-cum_in) 在 bf16
    # 上溢 inf → loss=NaN。exp(-4)≈0.018（一步即忘 98%），更负无信息增益，
    # 故 clamp 到 [-4,0]，把块内累积限制在 [-64,0]，远离溢出边界。
    logA = logA.clamp(min=-4.0, max=0.0)
    u = dt * x                                               # [B,Tp,D]
    logA = logA.view(B_, C, L, D)
    u = u.view(B_, C, L, D)
    Bv = Bv.view(B_, C, L, N)
    Cv = Cv.view(B_, C, L, N)
    xb = x.view(B_, C, L, D)

    cum_in = B.torch.cumsum(logA, dim=2)                     # [B,C,L,D]
    safe_in = B.torch.exp(cum_in.clamp(min=-80))             # [B,C,L,D]
    inv_in = B.torch.exp((-cum_in).clamp(max=80))            # [B,C,L,D]
    w = u * inv_in                                           # [B,C,L,D]

    # 块内：K[l,i] = Σ_n Cv[l,n]·Bv[i,n]，下三角（i<=l 因果）加权 w
    K = B.torch.einsum("bcln,bcin->bcli", Cv, Bv)            # [B,C,L,L]
    y1 = safe_in * B.torch.einsum("bcli,bcid->bcld", B.torch.tril(K), w)  # [B,C,L,D]

    # 块终点状态 S_end[d,n] = Σ_l w[l,d]·Bv[l,n]（收缩块内位置），供块间递推
    S_end = B.torch.einsum("bcld,bcln->bcdn", w, Bv)         # [B,C,D,N]
    A_chunk = B.torch.exp(cum_in[:, :, -1, :])               # [B,C,D] 每块总衰减
    h_end = safe_in[:, :, -1, :].unsqueeze(-1) * S_end       # [B,C,D,N] 每块终点状态

    h_cur = B.torch.zeros(B_, D, N, device=x.device, dtype=x.dtype)
    if h0 is not None:
        h_cur = h0                                           # 分块 prefill：从缓存状态续算
    H_list = [h_cur]
    for c in range(C):
        h_cur = A_chunk[:, c].unsqueeze(-1) * h_cur + h_end[:, c]
        if frozen_state:
            h_cur = _frozen_state(h_cur, state_bits)
        H_list.append(h_cur)
    H = B.torch.stack(H_list[:-1], dim=1)                    # [B,C,D,N]

    # 块间：Cv·(H·safe_in) = safe_in ⊙ (Cv @ H)
    y2 = safe_in * B.torch.einsum("bcln,bcdn->bcld", Cv, H)  # [B,C,L,D]

    y = y1 + y2 + Dv * xb                                    # [B,C,L,D]
    y = y.reshape(B_, Tp, D)[:, :T, :]
    if return_state:
        return y, h_cur                                      # h_T: [B,D,N]
    return y


def _delta_scan(x, k, v, q, w, a, Dv, return_state=False, h0=None):
    """串行 delta rule（正确优先，未并行化）：状态可「主动编辑」而非纯衰减。

    递推（每通道 d 独立，key/value/query 跨通道共享 [B,T,N]）：
        proj = (h_{t-1} · k̂_t)                        # 状态在 key 方向的投影
        h_t  = w_t ⊙ (h_{t-1} - a_t ⊙ proj·k̂_t) + a_t ⊙ v_t
        y_t  = (h_t · q_t).sum(-1) + D·x_t

    与衰减 SSM 的本质区别：衰减只能靠 exp 慢慢忘（被动遗忘），delta rule 先按 key
    方向精准擦除旧信息、再写入（主动编辑），长程精确召回更强。状态形状 [B,D,N]
    不变，显存账不变。串行实现正确优先，后续升级为 chunked 并行（WY 表示）。
    """
    B_, T, D = x.shape
    N = k.shape[-1]
    h = B.torch.zeros(B_, D, N, device=x.device, dtype=x.dtype)
    if h0 is not None:
        h = h0                                           # 分块 prefill：从缓存状态续算
    ys = []
    for t in range(T):
        kt = k[:, t]                                     # [B,N] 已单位化
        vt = v[:, t]                                     # [B,N]
        qt = q[:, t]                                     # [B,N]
        wt = w[:, t]                                     # [B,D]
        at = a[:, t]                                     # [B,D]
        proj = (h * kt[:, None, :]).sum(-1)              # [B,D]
        erase = proj[:, :, None] * kt[:, None, :]        # [B,D,N]
        h = wt[:, :, None] * (h - at[:, :, None] * erase) + at[:, :, None] * vt[:, None, :]
        ys.append((h * qt[:, None, :]).sum(-1) + Dv * x[:, t])
    y = B.torch.stack(ys, dim=1)                          # [B,T,D]
    if return_state:
        return y, h
    return y


class HelixSSM(B.nn.Module):
    """多尺度选择性状态空间：scalar×I 的 A + 输入依赖 Δ/B/C。"""

    def __init__(self, d_inner, d_state, n_scales, chunk=16, use_fused=False,
                 frozen_state=False, state_bits=8, use_ckpt=False):
        super().__init__()
        self.d_state = d_state
        self.n_scales = n_scales
        self.chunk = chunk
        self.use_fused = use_fused
        self.use_ckpt = use_ckpt
        self.frozen_state = frozen_state
        self.state_bits = state_bits
        # delta rule 开关：HELIX_DELTA=1 时状态演化从「纯衰减」升级为「主动编辑」。
        # 状态形状 [B,D,N] 不变，仅递推公式 + 遗忘门投影不同（与衰减并存用于对比评测）。
        self.delta = os.environ.get("HELIX_DELTA", "0") == "1"
        # 一次性投影出 B, C, dt 三部分
        self.x_proj = B.nn.Linear(d_inner, d_state * 2 + d_inner, bias=False)
        self.dt_proj = B.nn.Linear(d_inner, d_inner, bias=True)
        # delta rule 的遗忘门 w ∈ (0,1)：初始接近 1（几乎不遗忘，让「主动删除」主导）
        if self.delta:
            self.w_proj = B.nn.Linear(d_inner, d_inner, bias=True)
            B.nn.init.zeros_(self.w_proj.weight)
            B.nn.init.constant_(self.w_proj.bias, 3.0)
        # A：每尺度一个标量（log 形式，取负保证 A_bar ∈ (0,1)，状态稳定）。
        # 记忆半衰期 = ln2/(dt·|A|) 步。旧版 linspace(1, d_state) 让 |A| 全部 ≥1，
        # 配合 dt 初始 ~0.7，所有通道一步就忘（无长记忆通道）。
        # 新版对数均匀覆盖 [a_min, d_state]，让最慢通道 |A|≈a_min 能记住几十~上百步。
        # HELIX_LEGACY_A=1 回退旧初始化（用于前后对比评测）。
        legacy_a = os.environ.get("HELIX_LEGACY_A", "0") == "1"
        if legacy_a:
            A = B.torch.linspace(1, d_state, n_scales)
        else:
            a_min = 0.01
            A = B.torch.exp(B.torch.linspace(
                B.torch.log(B.torch.tensor(a_min)),
                B.torch.log(B.torch.tensor(float(d_state))),
                n_scales))
        self.A_log = B.nn.Parameter(B.torch.log(A))
        # dt_bias 初始化（Mamba 官方技巧）：让不同通道初始 dt 落在不同量级，
        # 覆盖长短记忆。bias = log(exp(dt_init)-1) 是 softplus 反函数。
        if not legacy_a:
            with B.torch.no_grad():
                dt_init = B.torch.rand(d_inner) * (0.1 - 0.001) + 0.001   # [0.001, 0.1]
                self.dt_proj.bias.copy_(B.torch.log(B.torch.exp(dt_init) - 1.0))
        self.D = B.nn.Parameter(B.torch.ones(d_inner))

    def forward(self, x, return_state=False, h0=None):
        B_, T, D = x.shape
        N = self.d_state
        S = self.n_scales

        xz = self.x_proj(x)                          # [B,T,2N+D]
        Bv = xz[:, :, :N]                            # [B,T,N]
        Cv = xz[:, :, N:2 * N]                       # [B,T,N]
        dt = B.F.softplus(self.dt_proj(xz[:, :, 2 * N:]))   # [B,T,D] 恒正
        dt = dt.clamp(max=2.0)                              # 数值保护：限制 dt 上限，避免 u=dt*x 溢出

        # delta rule 分支：主动编辑状态（先按 key 擦除、再写入），复用 Bv/Cv 槽位
        # 作 key/value/query，dt 作删除强度，w_proj 作遗忘门。早返回，不走衰减路径。
        if self.delta:
            k = B.F.normalize(Bv, dim=-1)            # key 单位化 [B,T,N]
            w = B.torch.sigmoid(self.w_proj(x))      # 遗忘门 [B,T,D]
            return _delta_scan(x, k, Cv, Cv, w, dt, self.D, return_state, h0)

        A = -B.torch.exp(self.A_log)                 # [S] 负标量
        # 把 D 个通道大致均分到 S 个尺度，每个尺度一个衰减标量
        group = B.torch.arange(D, device=x.device) * S // D   # [D]
        a = A[group]                                 # [D] 每通道的衰减标量

        # 融合算子（串行递归 forward + BPTT backward）：不材料化 [B,T,D,N]，
        # 训练/推理同构。GPU 实现序列上限 MAX_T=128（训练 max_seq=32 足够），
        # 超出或非 float32 时回退到分块 scan。
        # CUDA 上先确认 GPU 融合算子可用（csrc/ssm_gpu.hip 存在），避免 JIT 失败；
        # CPU 走 csrc/ssm_fused.cpp，不受影响。fused 不导出终态，prefill 时绕开。
        if (self.use_fused and not return_state and h0 is None and x.dtype == B.torch.float32
                and T <= 128 and (not x.is_cuda or ssm_cuda_fastpath())):
            return ssm_fused(x, Bv, Cv, dt, a, self.D)
        # 训练时用 recomputation（activation checkpointing）：forward 不存储 [B,T,D,N]
        # 中间态（显存大头），backward 重算。这是 Mamba 官方省显存技巧（Mamba 论文 §3.3.2），
        # 把 SSM 层的激活显存从 O(B·T·D·N) 降到 O(B·T·D)；数值上精确（重算非近似）。
        if self.use_ckpt and self.training and not return_state and h0 is None:
            return B.torch.utils.checkpoint.checkpoint(
                _ssm_chunked_scan, x, Bv, Cv, dt, a, self.D, self.chunk,
                self.frozen_state, self.state_bits, use_reentrant=False)
        # 分块 scan（块内 log-space 前缀和 + 块间递归）：数值稳定，支持任意长 T，
        # 避免全局前缀和依赖 clamp 硬截断在长序列下引入的系统性误差。
        return _ssm_chunked_scan(x, Bv, Cv, dt, a, self.D, self.chunk,
                                 self.frozen_state, self.state_bits,
                                 return_state=return_state, h0=h0)

    def step(self, x, h):
        """单 token 递推一步（增量解码）：复用上一时刻状态 h，不重算整段序列。

        x: [B, D]  当前 token 的输入特征（x_in）
        h: [B, D, N]  上一时刻的 SSM 状态
        返回 (y: [B, D], h_new: [B, D, N])。
        递推与 _ssm_chunked_scan 每步一致：h_t = exp(dt*a)·h_{t-1} + (dt·x_t)⊗B_t。
        """
        B_, D = x.shape
        N = self.d_state
        S = self.n_scales

        xz = self.x_proj(x)                              # [B, 2N+D]
        Bv = xz[:, :N]                                    # [B, N]
        Cv = xz[:, N:2 * N]                               # [B, N]
        dt = B.F.softplus(self.dt_proj(xz[:, 2 * N:]))    # [B, D]
        # 与 forward 的 dt.clamp(max=2.0) 严格对齐：训练走的是 forward，
        # 推理走 step，两处上限不一致会让实际执行的函数与训练学到的不同。
        dt = dt.clamp(max=2.0)

        # delta rule 增量递推（主动编辑），与 _delta_scan 每步一致
        if self.delta:
            kt = B.F.normalize(Bv, dim=-1)                # [B,N] 已单位化
            wt = B.torch.sigmoid(self.w_proj(x))          # [B,D]
            proj = (h * kt[:, None, :]).sum(-1)           # [B,D]
            erase = proj[:, :, None] * kt[:, None, :]     # [B,D,N]
            h_new = wt[:, :, None] * (h - dt[:, :, None] * erase) + dt[:, :, None] * Cv[:, None, :]
            y = (h_new * Cv[:, None, :]).sum(-1) + self.D * x
            return y, h_new

        A = -B.torch.exp(self.A_log)                      # [S]
        group = B.torch.arange(D, device=x.device) * S // D
        a = A[group]                                      # [D]

        logA = (dt * a).clamp(min=-4.0, max=0.0)          # 与 chunked scan 一致，防溢出
        decay = B.torch.exp(logA)                         # [B, D]
        h_new = decay.unsqueeze(-1) * h + (dt * x).unsqueeze(-1) * Bv.unsqueeze(-2)  # [B,D,N]
        if self.frozen_state:
            h_new = _frozen_state(h_new, self.state_bits)
        y = (Cv.unsqueeze(-2) * h_new).sum(-1) + self.D * x   # [B, D]
        return y, h_new


class MemorySlots(B.nn.Module):
    """显式记忆槽（B 方案）：可学习槽（B1）+ 动态写入槽（B2）的召回通路。

    补 SSM 压缩丢失的「精确 token 级信息」：
    - B1 静态槽：n_static 个可学习 key/value，端到端学高频模式/常识，查询时 softmax 召回；
    - B2 动态槽：按 stride 采样序列 token 写入 n_dyn 个槽（因果掩码），补罕见一次性信息的召回。
    二者输出相加，作为 Helix 的第三条通路，与 SSM（压缩全局）、窗口注意力（精确局部）互补。
    """

    def __init__(self, dim, n_static=64, n_dyn=64, n_heads=4, stride=8):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_static = n_static
        self.n_dyn = n_dyn
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.stride = stride
        self.q_proj = B.nn.Linear(dim, dim, bias=False)
        if n_static > 0:
            self.static_k = B.nn.Parameter(B.torch.zeros(n_static, dim))
            self.static_v = B.nn.Parameter(B.torch.zeros(n_static, dim))
            B.nn.init.normal_(self.static_k, std=0.02)
            B.nn.init.normal_(self.static_v, std=0.02)
        if n_dyn > 0:
            self.dyn_k = B.nn.Linear(dim, dim, bias=False)
            self.dyn_v = B.nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B_, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B_, T, H, hd)                   # [B,T,H,hd]
        scale = hd ** -0.5
        parts = []

        # B1 静态槽：可学习 key/value 广播到 batch，无因果掩码（全局常驻）
        if self.n_static > 0:
            sk = self.static_k.view(H, self.n_static, hd).unsqueeze(0)   # [1,H,M,hd]
            sv = self.static_v.view(H, self.n_static, hd).unsqueeze(0)
            scores = B.torch.einsum("bthd,bhmd->bthm", q, sk.expand(B_, -1, -1, -1)) * scale
            attn = B.F.softmax(scores, dim=-1)
            parts.append(B.torch.einsum("bthm,bhmd->bthd", attn,
                                        sv.expand(B_, -1, -1, -1)).reshape(B_, T, D))

        # B2 动态槽：按 stride 采样序列 token，最近 n_dyn 个（因果，与 step 环形槽对齐）。
        # 采样点 slot_pos 全是 stride 的倍数，同一 stride 块内所有 token 共享同一组 key，
        # 故只在 Ts=T/stride 个网格点上投影并取窗，键张量缩小 stride 倍。
        # 旧实现用 [T,n_dyn] 随机 gather，会物化 [B,T,n_dyn,D]（batch16 时 3.75GB×2/层），
        # 实测单层 40ms；本实现 7ms，前向误差 2e-6、梯度误差 8e-5（fp32 舍入级）。
        if self.n_dyn > 0:
            stride, M = self.stride, self.n_dyn
            Ts = (T + stride - 1) // stride
            pad_t = Ts * stride - T
            xp = B.F.pad(x, (0, 0, 0, pad_t)) if pad_t else x
            xs = xp[:, ::stride, :]                                   # [B,Ts,D] 采样点
            dk = self.dyn_k(xs).view(B_, Ts, H, hd)                   # [B,Ts,H,hd]
            dv = self.dyn_v(xs).view(B_, Ts, H, hd)
            # 因果窗口：第 j 个元素对应采样点 s-(M-1)+j，前置 M-1 个 pad 会被掩码
            dk_w = B.F.pad(dk, (0, 0, 0, 0, M - 1, 0)).unfold(1, M, 1)  # [B,Ts,H,hd,M]
            dv_w = B.F.pad(dv, (0, 0, 0, 0, M - 1, 0)).unfold(1, M, 1)
            qp = B.F.pad(q, (0, 0, 0, 0, 0, pad_t)) if pad_t else q   # 对齐到 Ts*stride
            q_b = qp.view(B_, Ts, stride, H, hd)                      # [B,Ts,stride,H,hd]
            scores = B.torch.einsum("bsrhd,bshdm->bsrhm", q_b, dk_w) * scale
            s_idx = B.torch.arange(Ts, device=x.device)
            m_idx = B.torch.arange(M, device=x.device)
            valid = (s_idx[:, None] + m_idx[None, :]) >= (M - 1)      # [Ts,M] 因果掩码
            scores = scores.masked_fill(~valid[None, :, None, None, :], float("-inf"))
            attn = B.F.softmax(scores, dim=-1)
            y_dyn = B.torch.einsum("bsrhm,bshdm->bsrhd", attn, dv_w)
            parts.append(y_dyn.reshape(B_, Ts * stride, D)[:, :T, :])

        if not parts:
            return B.torch.zeros_like(x)
        return sum(parts)

    def step(self, x, cache):
        """单 token 召回：B1 静态槽每步直接检索；B2 动态槽按 stride 环形写入缓存。"""
        B_, D = x.shape
        H, hd = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B_, H, hd)                            # [B,H,hd]
        scale = hd ** -0.5
        parts = []

        if self.n_static > 0:
            sk = self.static_k.view(H, self.n_static, hd)             # [H,M,hd]
            sv = self.static_v.view(H, self.n_static, hd)
            scores = B.torch.einsum("bhd,hmd->bhm", q, sk) * scale
            attn = B.F.softmax(scores, dim=-1)
            parts.append(B.torch.einsum("bhm,hmd->bhd", attn, sv).reshape(B_, D))

        if self.n_dyn > 0:
            mem_k = cache["mem_k"]                                    # [B,M,D]
            mem_v = cache["mem_v"]
            pos = cache["pos"]
            if isinstance(pos, int):
                if pos % self.stride == 0:
                    k = self.dyn_k(x)
                    v = self.dyn_v(x)
                    w = cache["mem_w"]
                    mem_k[:, w] = k
                    mem_v[:, w] = v
                    cache["mem_w"] = (w + 1) % self.n_dyn
                    cache["mem_n"] = min(cache["mem_n"] + 1, self.n_dyn)
            else:
                # 批内各序列的 pos 不同：只有到 stride 边界的行才写入
                due = pos % self.stride == 0                        # [B] bool
                rows = due.nonzero(as_tuple=True)[0]
                if rows.numel():
                    w = cache["mem_w"]
                    mem_k[rows, w[rows]] = self.dyn_k(x)[rows]
                    mem_v[rows, w[rows]] = self.dyn_v(x)[rows]
                    cache["mem_w"] = (w + due.long()) % self.n_dyn
                    cache["mem_n"] = B.torch.clamp(
                        cache["mem_n"] + due.long(), max=self.n_dyn)
            filled = cache["mem_n"]
            dk = mem_k.view(B_, self.n_dyn, H, hd).transpose(1, 2)
            dv = mem_v.view(B_, self.n_dyn, H, hd).transpose(1, 2)
            scores = B.torch.einsum("bhd,bhmd->bhm", q, dk) * scale
            if isinstance(filled, int):
                if filled < self.n_dyn:
                    mask = B.torch.arange(self.n_dyn, device=x.device) >= filled
                    scores = scores.masked_fill(mask[None, None, :], float("-inf"))
            elif bool((filled < self.n_dyn).any()):
                mask = B.torch.arange(self.n_dyn, device=x.device)[None, :] >= filled[:, None]
                scores = scores.masked_fill(mask[:, None, :], float("-inf"))
            attn = B.F.softmax(scores, dim=-1)
            parts.append(B.torch.einsum("bhm,bhmd->bhd", attn, dv).reshape(B_, D))

        y = sum(parts) if parts else B.torch.zeros_like(x)
        return y, cache


class RouteGate(B.nn.Module):
    """RouteGate（MoD，Mixture-of-Depths）：预测每个 token 是否执行完整全局通路。

    训练：soft 门控 g = sigmoid(gate(x)) ∈ (0,1)，用 g 加权全局+局部通路输出，
         低信息 token（标点/助词）的 SSM+注意力贡献被端到端衰减。
    推理：转硬门控 g > 0.5 决定是否执行 SSM 递推（省 O(d_inner·d_state) 算力）。
    """

    def __init__(self, dim):
        super().__init__()
        self.gate = B.nn.Linear(dim, 1, bias=False)
        B.nn.init.zeros_(self.gate.weight)   # sigmoid(0)=0.5 起点，不改变初始行为

    def forward(self, x):
        return B.torch.sigmoid(self.gate(x))   # [B,T,1]


class PrefrontalGate(B.nn.Module):
    """前额叶慢门控（DynaMoE 的最小可移植版）：用「上下文摘要」而非当前 token 选专家。

    DynaMoE（PNAS 2020）的门控网络读的是慢速上下文而非瞬时输入，输出对各专家的
    选择分布；去掉门控（lesion）后专家保持不变。本实现取最小几何：
        s_t = mean(out_1..out_t)          # 因果累积均值 = 慢状态
        bias_t = W_pfc · s_t              # 对专家 logits 的偏置（零初始化）
    再把它加到同层 MoE router 的 logits 上。零初始化 -> 与不加时逐位一致，
    因此可在同一 ckpt 上做严格 A/B。
    """

    def __init__(self, dim, n_experts):
        super().__init__()
        self.proj = B.nn.Linear(dim, n_experts, bias=False)
        B.nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        """x: [B,T,D] -> [B,T,E]；偏置来自因果累积均值（不看未来）。"""
        T = x.shape[1]
        cs = B.torch.cumsum(x, dim=1)
        denom = B.torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        return self.proj(cs / denom)


class MoEFFN(B.nn.Module):
    """稀疏混合专家通道混合（MoE）：router 选 top-k 专家，稀疏激活省算力。

    总参数 = n_experts × FFN 参数（横向扩知识容量），但每个 token 只激活 top_k
    个专家（省算力），是「大参数量 + 省算力」的标准解法（DeepSeek-MoE / Mixtral）。
    只解决知识容量，不提升单 token 推理深度。

    route_bias: [B,T,E] 外部路由偏置（前额叶慢门控注入），None 时与原来逐位一致。
    """

    def __init__(self, dim, n_experts=8, top_k=2, ffn_mult=4, dropout=0.0, tier_store=None):
        super().__init__()
        assert 0 < top_k <= n_experts, "top_k 必须满足 0 < top_k <= n_experts"
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.ffn_mult = ffn_mult
        hidden = int(dim * ffn_mult)
        self.router = B.nn.Linear(dim, n_experts, bias=False)
        # 专家权重用 3D Parameter（[E, in, out]），便于 INT8 量化时按专家切分
        self.w1 = B.nn.Parameter(B.torch.empty(n_experts, dim, hidden))
        self.w2 = B.nn.Parameter(B.torch.empty(n_experts, hidden, dim))
        self.qat_bits = None
        self.dropout = B.nn.Dropout(dropout)
        # 可选多级存储（colibri multitiering）：推理时按需流式加载专家；
        # None 表示常驻 GPU 的原路径（训练默认），数值/路由语义不变。
        self.tier_store = tier_store
        std = 0.02
        B.nn.init.normal_(self.router.weight, std=std)
        B.nn.init.normal_(self.w1, std=std)
        B.nn.init.normal_(self.w2, std=std)

    def forward(self, x, route_bias=None):
        B_, T, D = x.shape
        # QAT：专家权重是裸 Parameter，随 self.qat_bits 做伪量化（与 Linear 的 QAT 一致）
        w1, w2 = self.w1, self.w2
        if self.qat_bits:
            w1 = B.fake_quantize(w1, self.qat_bits)
            w2 = B.fake_quantize(w2, self.qat_bits)
        logits = self.router(x)                                    # [B,T,E]
        if route_bias is not None:
            logits = logits + route_bias                           # 前额叶慢门控偏置
        topk_w, topk_idx = B.torch.topk(logits, self.top_k, dim=-1)  # [B,T,K]
        gates = B.F.softmax(topk_w, dim=-1)                        # [B,T,K]
        flat_expert = topk_idx.reshape(-1)                         # [B*T*K]
        flat_gate = gates.reshape(-1)                              # [B*T*K]
        token_idx = B.torch.arange(B_ * T, device=x.device).repeat_interleave(self.top_k)
        sel_x = x.reshape(B_ * T, D)[token_idx]                    # [B*T*K,D]
        y = B.torch.zeros(B_ * T, D, device=x.device, dtype=x.dtype)

        # GearAlign（齿对齐）：路由后按专家重排 token，让每个专家的计算连续，
        # 消除按布尔掩码 gather/scatter 的"接口绕路"（韬定律 Gear Ratio 的软件版，
        # 接口完全对齐 ≈ 比值 1）。数值与重排前一致：每个 token 的 top_k 个专家
        # 互不相同，同一 (row, expert) 只累加一次，累加顺序仍按专家升序。
        order = B.torch.argsort(flat_expert)
        f_sorted = flat_expert[order]
        x_sorted = sel_x[order]
        g_sorted = flat_gate[order].unsqueeze(-1)
        t_sorted = token_idx[order]
        bounds = B.torch.searchsorted(f_sorted, B.torch.arange(self.n_experts, device=x.device), right=False)
        ends = B.torch.cat([bounds[1:], B.torch.tensor([f_sorted.numel()], device=x.device)])
        if self.tier_store is not None and not self.training:
            # 多级存储推理（colibri multitiering）：只按需加载被路由命中的专家
            for e_idx in range(self.n_experts):
                lo, hi = int(bounds[e_idx]), int(ends[e_idx])
                if lo >= hi:
                    continue
                e = int(f_sorted[lo])
                w1e, w2e = self.tier_store.materialize(e, x.device)
                h = B.F.gelu(x_sorted[lo:hi] @ w1e)                # [n,hidden]
                y.index_add_(0, t_sorted[lo:hi], (h @ w2e) * g_sorted[lo:hi])
            self.tier_store.note(flat_expert.cpu())                 # 累计路由热度
        else:
            for e in range(self.n_experts):
                lo, hi = int(bounds[e]), int(ends[e])
                if lo >= hi:
                    continue
                h = self.dropout(B.F.gelu(x_sorted[lo:hi] @ w1[e]))  # [n,hidden]
                y.index_add_(0, t_sorted[lo:hi], (h @ w2[e]) * g_sorted[lo:hi])
        return y.reshape(B_, T, D)


class HelixBlock(B.nn.Module):
    """Helix 残差块：全局多尺度 SSM + 局部窗口注意力 + 门控融合。

    可选省算力开关（训练时按需开启，见框架说明）：
    - kv_heads：GQA 分组查询注意力，KV head 数 < Q head 数，省 KV 计算；
    - use_mla/kv_rank：MLA 多头潜在注意力，K/V 走低秩 latent 压缩；
    - use_moe/n_experts/top_k：MoE 稀疏混合专家通道混合，稀疏激活省算力。
    """

    def __init__(self, embed, d_state, n_scales, window, n_heads, expand, dropout,
                 qkv_rank=0, use_hadamard=False, use_fused=False,
                 kv_heads=None, use_mla=False, kv_rank=0,
                 use_moe=False, n_experts=8, moe_top_k=2, moe_ffn_mult=4,
                 use_route_gate=False, frozen_state=False, state_bits=8,
                 use_ckpt=False, use_rope=True, rope_theta=10000.0,
                 fuse_window=False, use_rwkv_cm=False,
                 use_memory=False, n_mem_static=64, n_mem_dyn=64, mem_stride=8,
                 n_mem_heads=4, use_msm=False, msm_blocks=64, msm_heads=4,
                 msm_chunk=64, use_ssm=True, use_window=True, use_neuromod=False,
                 use_pfc_gate=False):
        super().__init__()
        d_inner = int(expand * embed)
        assert d_inner % n_heads == 0, "d_inner 必须能被 n_heads 整除"
        self.d_inner = d_inner
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        # RoPE 需要 head_dim 为偶数（两两分组旋转）；奇数时自动降级为无位置编码
        self.use_rope = use_rope and (self.head_dim % 2 == 0)
        self.rope_theta = rope_theta
        self.fuse_window = fuse_window
        self.kv_heads = kv_heads if kv_heads is not None else n_heads
        assert n_heads % self.kv_heads == 0, "n_heads 必须能被 kv_heads 整除（GQA）"
        self.window = window
        self.qkv_rank = qkv_rank
        self.use_mla = use_mla
        # Hadamard 通道混合只在方阵情况（d_inner == embed）成立，其余情况给出提示
        if use_hadamard and d_inner != embed:
            warnings.warn(
                f"Hadamard 通道混合仅在 d_inner==embed 时生效（当前 d_inner={d_inner} != embed={embed}），已自动禁用。"
            )
        self.use_hadamard = use_hadamard and d_inner == embed
        self.use_moe = use_moe and not self.use_hadamard
        self.use_route_gate = use_route_gate
        # RWKV 式 channel-mixing：与 MoE/Hadamard 互斥（它们已是通道混合增强）
        self.use_rwkv_cm = use_rwkv_cm and not self.use_moe and not self.use_hadamard
        self.ln = B.nn.LayerNorm(embed)
        self.route_gate = RouteGate(embed) if use_route_gate else None
        if self.use_hadamard:
            self.mix_x = HadamardMix(d_inner)
            self.mix_z = HadamardMix(d_inner)
        else:
            self.in_proj = B.nn.Linear(embed, 2 * d_inner, bias=False)
        self.ssm = HelixSSM(d_inner, d_state, n_scales, use_fused=use_fused,
                            frozen_state=frozen_state, state_bits=state_bits,
                            use_ckpt=use_ckpt)
        # Q 投影（独立，n_heads 个 head）
        if qkv_rank > 0:
            self.q_down = B.nn.Linear(d_inner, qkv_rank, bias=False)
            self.q_up = B.nn.Linear(qkv_rank, n_heads * self.head_dim, bias=False)
        else:
            self.q_proj = B.nn.Linear(d_inner, n_heads * self.head_dim, bias=False)
        # K/V 投影：MLA 低秩 latent 压缩 / 普通（GQA 下 kv_heads 个 head）
        if use_mla:
            r = kv_rank if kv_rank > 0 else max(self.kv_heads * self.head_dim // 2, 1)
            self.kv_rank = r
            self.kv_down = B.nn.Linear(d_inner, r, bias=False)
            self.k_up = B.nn.Linear(r, self.kv_heads * self.head_dim, bias=False)
            self.v_up = B.nn.Linear(r, self.kv_heads * self.head_dim, bias=False)
        else:
            self.kv_proj = B.nn.Linear(d_inner, 2 * self.kv_heads * self.head_dim, bias=False)
        # 通道混合：Hadamard / MoE / dense 三选一
        if self.use_hadamard:
            self.out_mix = HadamardMix(d_inner)
        else:
            if self.use_moe:
                self.moe = MoEFFN(d_inner, n_experts, moe_top_k, moe_ffn_mult, dropout)
                # 前额叶慢门控：用因果累积均值给专家路由加偏置（零初始化）
                self.pfc = PrefrontalGate(d_inner, n_experts) if use_pfc_gate else None
            # RWKV 式 channel-mixing（squared-ReLU 门控）：补足通道混合的非线性
            if self.use_rwkv_cm:
                self.cm_r = B.nn.Linear(d_inner, d_inner, bias=False)
                self.cm_k = B.nn.Linear(d_inner, d_inner, bias=False)
                self.cm_v = B.nn.Linear(d_inner, d_inner, bias=False)
            self.out_proj = B.nn.Linear(d_inner, embed, bias=False)
        # 显式记忆槽（B 方案）：静态可学习槽（B1）+ 动态写入槽（B2），作用于 d_inner 空间
        self.memory = MemorySlots(d_inner, n_static=n_mem_static, n_dyn=n_mem_dyn,
                                  n_heads=n_mem_heads, stride=mem_stride) if use_memory else None
        # MSM 哈希分块记忆：N 个独立块 + 纯加性增量写，块间/时间分块均可并行
        self.msm = MSM(d_inner, mem_dim=d_inner, n_blocks=msm_blocks,
                       n_heads=msm_heads, chunk=msm_chunk,
                       use_neuromod=use_neuromod) if use_msm else None
        self.use_ssm = use_ssm
        self.use_window = use_window
        # 调质增益（DA/NE/ACh/5-HT）：作用于残差输出，零初始化 -> 恒等
        self.mod_scale = NeuromodScale(embed) if use_neuromod else None
        self.dropout = B.nn.Dropout(dropout)

    def _window_attn(self, x, pos0=0, return_kv=False, past_k=None, past_v=None):
        """整段窗口注意力。pos0 为 x 首 token 的绝对位置（分块 prefill 续算用）；
        return_kv=True 时返回 (out, k, v)，k/v 为 [B,H,T,hd] 已旋转，供 cache 导出。
        past_k/past_v 为已缓存的最近窗口 K/V（[B,H,W,hd]，含 GQA 展开与 RoPE），
        分块 prefill 时拼在左侧参与带状注意力，保证跨块上下文可见。"""
        B_, T, D = x.shape
        H, KH, hd = self.n_heads, self.kv_heads, self.head_dim
        if self.qkv_rank > 0:
            q = self.q_up(self.q_down(x))
        else:
            q = self.q_proj(x)
        q = q.view(B_, T, H, hd).transpose(1, 2)      # [B,H,T,hd]
        if self.use_mla:
            lat = self.kv_down(x)
            k = self.k_up(lat).view(B_, T, KH, hd)
            v = self.v_up(lat).view(B_, T, KH, hd)
        else:
            kv = self.kv_proj(x).view(B_, T, 2, KH, hd)
            k, v = kv.unbind(2)                      # 各 [B,T,KH,hd]
        if KH < H:
            g = H // KH                              # 每组 query head 共享 KV
            k = k.repeat_interleave(g, dim=2)        # [B,T,H,hd]
            v = v.repeat_interleave(g, dim=2)
        k = k.transpose(1, 2)                        # [B,H,T,hd]
        v = v.transpose(1, 2)                        # [B,H,T,hd]
        # RoPE：q/k 按各自绝对位置旋转，q·k 只依赖相对位置（O(T·hd)，线性）
        if self.use_rope:
            pos = B.torch.arange(pos0, pos0 + T, device=x.device)
            cos, sin = _rope_embed(pos, hd, self.rope_theta, x.device, x.dtype)
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)
        W = self.window
        # 融合窗口注意力（HIP）：不物化 k_band/v_band，O(T·W)。条件不满足时回退 unfold。
        if (self.fuse_window and not return_kv and x.is_cuda and window_cuda_fastpath()
                and x.dtype == B.torch.float32 and hd <= 128 and W <= 64):
            out = window_attn_fused(q, k, v, W, hd ** -0.5)   # [B,H,T,hd]
            return out.transpose(1, 2).reshape(B_, T, D)
        # SwiftWindow：构造带状 K/V，scores 为 [B,H,T,W]（O(T·W)，非 O(T²)）
        # 保持线性/窗口复杂度是本框架核心设计目标，不能用 O(T²) 全注意力替代。
        # 分块 prefill 时左侧拼上缓存的 W-1 个历史 K/V（绝对值 < 0 的占位由掩码剔除）
        k_new, v_new = k, v                          # 本块新增 K/V（供 cache 导出）
        P = 0
        if past_k is not None and W > 1:
            k = B.torch.cat([past_k[:, :, -(W - 1):], k], dim=2)
            v = B.torch.cat([past_v[:, :, -(W - 1):], v], dim=2)
            P = W - 1
        k_pad = B.F.pad(k, (0, 0, W - 1, 0))         # [B,H,P+T+W-1,hd]
        v_pad = B.F.pad(v, (0, 0, W - 1, 0))
        k_band = k_pad.unfold(2, W, 1)[:, :, P:P + T]   # [B,H,T,hd,W]
        v_band = v_pad.unfold(2, W, 1)[:, :, P:P + T]
        scale = hd ** -0.5
        scores = B.torch.einsum("bhtd,bhtdw->bhtw", q, k_band) * scale   # [B,H,T,W]
        # 因果掩码：key 绝对位置 s = pos0 + t-(W-1)+d，有效 s >= 0
        d_idx = B.torch.arange(W, device=x.device)
        t_idx = B.torch.arange(T, device=x.device)
        valid = (pos0 + t_idx[:, None] - (W - 1) + d_idx[None, :]) >= 0   # [T,W]
        scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
        attn = B.F.softmax(scores, dim=-1)           # [B,H,T,W]
        out = B.torch.einsum("bhtw,bhtdw->bthd", attn, v_band)   # [B,T,H,hd]
        out = out.reshape(B_, T, D)
        if return_kv:
            return out, k_new, v_new
        return out

    def _window_attn_step(self, x, k_cache, v_cache, pos):
        """单 token 窗口注意力（增量解码）：只对缓存中最近 window 个 K/V 做因果 softmax。

        x: [B, D]  当前 token 输入（x_in）
        k_cache/v_cache: [B, H, W, hd]，按时间升序排列（slot i = 绝对位置 pos-(W-1)+i）
        pos: 当前 token 的绝对位置（0 起）；int 或 [B]（批内各序列可处于不同位置）
        返回 (out: [B, D], k_cache, v_cache)（缓存原地更新后返回）。
        """
        B_, D = x.shape
        per_seq = not isinstance(pos, int)
        H, KH, hd = self.n_heads, self.kv_heads, self.head_dim
        if self.qkv_rank > 0:
            q = self.q_up(self.q_down(x))
        else:
            q = self.q_proj(x)
        q = q.view(B_, H, hd)                          # [B,H,hd]
        if self.use_mla:
            lat = self.kv_down(x)
            k = self.k_up(lat).view(B_, KH, hd)
            v = self.v_up(lat).view(B_, KH, hd)
        else:
            kv = self.kv_proj(x).view(B_, 2, KH, hd)
            k, v = kv.unbind(1)                        # 各 [B,KH,hd]
        if KH < H:
            g = H // KH
            k = k.repeat_interleave(g, dim=1)          # [B,H,hd]
            v = v.repeat_interleave(g, dim=1)

        # RoPE：q/k 都按当前绝对位置 pos 旋转；cache 存已旋转 k，
        # 故 q_pos·k_slot 只依赖相对位置（与训练版 _window_attn 一致）。
        if self.use_rope:
            if per_seq:
                # 每条序列按自己的绝对位置旋转：[B,half] -> [B,1,half] 供 [B,H,hd] 广播
                cos, sin = _rope_embed(pos, hd, self.rope_theta, x.device, x.dtype)
                cos, sin = cos[:, None, :], sin[:, None, :]
            else:
                pos_t = B.torch.tensor([pos], device=x.device)
                cos, sin = _rope_embed(pos_t, hd, self.rope_theta, x.device, x.dtype)
                cos, sin = cos.squeeze(0), sin.squeeze(0)   # [hd//2]
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)

        # 移位 + 追加：slot i 存绝对位置 pos-(W-1)+i 的 K/V（早于 0 的位置为 0 占位，会被掩码）
        W = self.window
        if W > 1:
            k_cache[:, :, :-1, :] = k_cache[:, :, 1:, :].clone()
            v_cache[:, :, :-1, :] = v_cache[:, :, 1:, :].clone()
        k_cache[:, :, -1, :] = k
        v_cache[:, :, -1, :] = v

        scale = hd ** -0.5
        scores = B.torch.einsum("bhd,bhwd->bhw", q, k_cache) * scale   # [B,H,W]
        idx = B.torch.arange(W, device=x.device)
        if per_seq:
            valid = (pos[:, None] - (W - 1) + idx[None, :]) >= 0   # [B,W]
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        else:
            valid = (pos - (W - 1) + idx) >= 0
            scores = scores.masked_fill(~valid[None, None, :], float("-inf"))
        attn = B.F.softmax(scores, dim=-1)              # [B,H,W]
        out = B.torch.einsum("bhw,bhwd->bhd", attn, v_cache)   # [B,H,hd]
        return out.reshape(B_, D), k_cache, v_cache

    def forward(self, x, mod=None):
        res = x
        x = self.ln(x)
        if self.use_hadamard:
            x_in = self.mix_x(x)
            z = self.mix_z(x)
        else:
            xz = self.in_proj(x)                     # [B,T,2*d_inner]
            x_in, z = xz.chunk(2, dim=-1)            # 各 [B,T,d_inner]
        y_global = self.ssm(x_in) if self.use_ssm else 0          # 全局选择性状态
        y_local = self._window_attn(x_in) if self.use_window else 0   # 局部精确召回
        y_mem = self.memory(x_in) if self.memory is not None else 0   # 显式记忆召回（B 方案）
        y_msm = self.msm(x_in) if self.msm is not None else 0         # 哈希分块记忆（MSM，ACh 调写入）
        out = (y_global + y_local + y_mem + y_msm) * B.F.silu(z)
        if self.use_route_gate:
            out = out * self.route_gate(x)           # 低信息 token 衰减全局通路
        if self.use_moe:
            # 前额叶慢门控：序列内因果累积均值（不看未来）-> 专家路由偏置
            rb = self.pfc(out) if getattr(self, "pfc", None) is not None else None
            out = self.moe(out, rb)                  # 稀疏专家通道混合
        if self.use_rwkv_cm:
            r = B.torch.sigmoid(self.cm_r(out))
            k = self.cm_k(out)
            v = self.cm_v(out)
            out = r * (v * B.F.relu(k) ** 2)         # RWKV-6 squared-ReLU 门控
        out = self.out_mix(out) if self.use_hadamard else self.out_proj(out)
        out = self.dropout(out)
        if self.mod_scale is not None:
            # 逐 token 新奇度替换 ACh 维 -> 调制在 token 维有差异，不会被权重吸收
            nov = token_novelty(res) if mod is not None else None
            out = self.mod_scale(out, mod, nov)
        return res + out

    def prefill(self, x, cache):
        """整段前向（并行 prefill）：返回整段隐状态，并把 SSM 终态与窗口 KV 写入 cache。

        仅当本层不启用有状态附属模块（memory/msm/moe/neuromod）时可用，
        否则由 HelixLM.prefill 回退逐 token。分块 prefill 时 cache['pos']
        给出当前绝对位置，窗口 RoPE 与 cache 槽位都按绝对位置对齐。
        """
        res = x
        x = self.ln(x)
        if self.use_hadamard:
            x_in = self.mix_x(x)
            z = self.mix_z(x)
        else:
            xz = self.in_proj(x)                     # [B,T,2*d_inner]
            x_in, z = xz.chunk(2, dim=-1)
        pos0 = cache["pos"]
        if not isinstance(pos0, int):
            # 批内张量位置：分块 prefill 要求所有序列处于同一位置，才能共用整段 mask
            flat = pos0.reshape(-1)
            if bool((flat != flat[0]).any()):
                raise ValueError("分块 prefill 要求批内位置一致，请逐序列调用")
            pos0 = int(flat[0])
        past_k = cache["k"] if pos0 > 0 else None
        past_v = cache["v"] if pos0 > 0 else None
        y_global, h_new = self.ssm(x_in, return_state=True,
                                   h0=cache["ssm"] if pos0 > 0 else None)   # h_new: [B,D,N]
        y_local, k_new, v_new = self._window_attn(
            x_in, pos0=pos0, return_kv=True,
            past_k=past_k, past_v=past_v)                        # 各 [B,H,T,hd]
        out = (y_global + y_local) * B.F.silu(z)
        if self.use_route_gate:
            out = out * self.route_gate(x)
        if self.use_rwkv_cm:
            r = B.torch.sigmoid(self.cm_r(out))
            k = self.cm_k(out)
            v = self.cm_v(out)
            out = r * (v * B.F.relu(k) ** 2)
        out = self.out_mix(out) if self.use_hadamard else self.out_proj(out)
        out = self.dropout(out)
        # 导出增量解码所需状态：SSM 终态 + 最近 W 个窗口 K/V（不足 W 时保留旧槽位）
        W = self.window
        cache["ssm"] = h_new
        cache["k"] = B.torch.cat([cache["k"], k_new], dim=2)[:, :, -W:]
        cache["v"] = B.torch.cat([cache["v"], v_new], dim=2)[:, :, -W:]
        cache["pos"] += x.shape[1]
        return res + out

    def step(self, x, cache):
        """单 token 前向（增量解码）：复用 cache 里的 SSM 状态与窗口 KV，O(1) 每步。

        x: [B, embed]  当前 token 的残差流输入
        cache: dict，含 'ssm' [B,D,N]、'k'/'v' [B,H,W,hd]、'pos' int
        返回 (out: [B, embed], cache)（cache 原地更新后返回，便于链式调用）。
        """
        res = x
        x = self.ln(x)
        if self.use_hadamard:
            x_in = self.mix_x(x)
            z = self.mix_z(x)
        else:
            xz = self.in_proj(x)                     # [B, 2*d_inner]
            x_in, z = xz.chunk(2, dim=-1)            # 各 [B, d_inner]
        y_global, h_new = self.ssm.step(x_in, cache["ssm"])
        y_local, k_new, v_new = self._window_attn_step(x_in, cache["k"], cache["v"], cache["pos"])
        # 记忆通路未启用时不做 +0：省掉每一步两次广播加法（解码热路径）。
        acc = y_global + y_local
        if self.memory is not None:
            y_mem, cache = self.memory.step(x_in, cache)   # 显式记忆召回（B 方案）
            acc = acc + y_mem
        if self.msm is not None:
            y_msm, cache = self.msm.step(x_in, cache)      # 哈希分块记忆（MSM，ACh 调写入）
            acc = acc + y_msm
        out = acc * B.F.silu(z)
        if self.use_route_gate:
            out = out * self.route_gate(x)           # x: [B,embed] -> [B,1]
        if self.use_moe:
            rb = None
            if getattr(self, "pfc", None) is not None:
                # 慢状态用「到当前步的均值」：与训练期累积均值同口径。
                # 计数按序列维护（[B,1]），批内各序列步数可以不同。
                s = cache.get("pfc_sum")
                n = cache.get("pfc_n")
                if s is None:
                    s = out.new_zeros(out.shape[0], 1, out.shape[-1])
                    n = out.new_zeros(out.shape[0], 1)
                s = s + out.unsqueeze(1)
                n = n + 1
                cache["pfc_sum"], cache["pfc_n"] = s, n
                rb = self.pfc(s / n)                     # [B,1,E]
            out = self.moe(out.unsqueeze(1), rb).squeeze(1)   # MoE 期望 [B,T,D]
        if self.use_rwkv_cm:
            r = B.torch.sigmoid(self.cm_r(out))
            k = self.cm_k(out)
            v = self.cm_v(out)
            out = r * (v * B.F.relu(k) ** 2)         # RWKV-6 squared-ReLU 门控
        out = self.out_mix(out) if self.use_hadamard else self.out_proj(out)
        out = self.dropout(out)
        if self.mod_scale is not None:
            m = cache.get("mod", None)
            nov = None
            if m is not None:
                prev = cache.get("prev_x")
                if prev is None:
                    nov = B.torch.full((x.shape[0],), 0.5, device=x.device, dtype=x.dtype)
                else:
                    cos = (B.F.normalize(x, dim=-1)
                           * B.F.normalize(prev, dim=-1)).sum(dim=-1)
                    nov = (0.5 * (1.0 - cos)).clamp(0.0, 1.0)
                cache["prev_x"] = x
            out = self.mod_scale(out, m, nov)
        cache["ssm"] = h_new
        cache["k"] = k_new
        cache["v"] = v_new
        cache["pos"] += 1
        # out 是新建张量，原地加残差可省一次 [B,embed] 分配（解码热路径）。
        return out.add_(res), cache


class HelixLM(B.nn.Module):
    """Helix 语言模型（无位置编码 + 独立输出头 + 可选 Engram/Hadamard）。"""

    # 连续批处理：SSM/窗口状态大小固定，可直接沿 batch 维拼装（无增长 KV）。
    # engram / MSM 带历史或待写入状态，scheduler 会自动回退逐条 step。
    supports_batched_decode = True
    batched_decode_kind = "ssm"

    def __init__(self, vocab_size, embed, num_layers, max_seq, dropout,
                 d_state=16, n_scales=2, window=16, n_heads=4, expand=1, qkv_rank=None,
                 use_engram=False, engram_slots=1024, use_hadamard=False,
                 shared_layers=False, use_fused=False,
                 kv_heads=None, use_mla=False, kv_rank=0,
                 use_moe=False, n_experts=8, moe_top_k=2, moe_ffn_mult=4,
                 use_route_gate=False, frozen_state=False, state_bits=8,
                 early_exit_layers=None, grad_checkpoint=False, use_ckpt=False,
                 use_rope=True, rope_theta=10000.0, fuse_window=False,
                 use_rwkv_cm=False, use_memory=False, n_mem_static=64,
                 n_mem_dyn=64, mem_stride=8, n_mem_heads=4,
                 use_msm=False, msm_blocks=64, msm_heads=4, msm_chunk=64,
                 use_ssm=True, use_window=True, use_neuromod=False,
                 use_pfc_gate=False):
        super().__init__()
        self.max_seq = max_seq
        self.num_layers = num_layers
        self.shared_layers = shared_layers
        self.grad_checkpoint = grad_checkpoint
        # 当前调质向量（[4] 或 [B,4]），由 train.py 每步 set_neuromod() 更新；
        # None = 不调制（等价 m=0 的基线脑状态，零初始化时与不开启逐位一致）。
        self._mod = None
        d_inner = int(expand * embed)
        if qkv_rank is None:
            qkv_rank = max(d_inner // 2, 1)   # 默认低秩 rank = d_inner//2
        self.tok_emb = B.nn.Embedding(vocab_size, embed)
        # Engram：哈希 n-gram 查表记忆，把静态知识从权重移到 gather（零 matmul FLOPs）
        self.engram = Engram(embed, n_slots=engram_slots) if use_engram else None
        # EarlyRise：自适应层深，在中间层挂早退头（branchyNet 式），
        # 简单 token 浅层即可高置信度提前出，省深层计算。
        self.early_exit_layers = list(early_exit_layers or [])
        self.early_exit_set = set(self.early_exit_layers)
        self.early_heads = B.nn.ModuleDict({
            str(l): B.nn.Linear(embed, vocab_size, bias=False)
            for l in self.early_exit_layers
        })
        # 跨层权重共享：只建一个 HelixBlock，前向循环复用 num_layers 次，
        # 参数降为原来的 1/num_layers（ALBERT 式），靠同一层反复执行补回深度。
        n_blocks = 1 if shared_layers else num_layers
        self.layers = B.nn.ModuleList([
            HelixBlock(embed, d_state, n_scales, window, n_heads, expand, dropout,
                       qkv_rank, use_hadamard, use_fused,
                       kv_heads, use_mla, kv_rank,
                       use_moe, n_experts, moe_top_k, moe_ffn_mult,
                       use_route_gate, frozen_state, state_bits, use_ckpt,
                       use_rope, rope_theta, fuse_window, use_rwkv_cm,
                       use_memory, n_mem_static, n_mem_dyn, mem_stride, n_mem_heads,
                       use_msm, msm_blocks, msm_heads, msm_chunk,
                       use_ssm, use_window, use_neuromod, use_pfc_gate)
            for _ in range(n_blocks)
        ])
        self.ln_final = B.nn.LayerNorm(embed)
        # 独立输出头（不用权重绑定）：权重绑定 + 残差会让 logits 天然偏向
        # 复制当前 token（embedding self-dot 峰值），破坏 next-token 预测
        self.out_head = B.nn.Linear(embed, vocab_size, bias=False)
        self._init_weights(num_layers)

    @classmethod
    def from_checkpoint(cls, path, device=None, dropout=0.0):
        """从 train.py save_checkpoint 保存的 ckpt 重建模型并加载权重（推理用）。

        ckpt 元数据含全部结构超参；旧版 ckpt 缺省字段回退到默认值。
        """
        ckpt = B.torch.load(path, map_location="cpu", weights_only=False)
        # 部分 ckpt（Kernifer SFT）把结构超参放在顶层 meta 子字典里，
        # 摊平后下面的 get 调用无需区分两种保存格式。
        if isinstance(ckpt.get("meta"), dict):
            ckpt = {**ckpt["meta"], **{k: v for k, v in ckpt.items() if k != "meta"}}
        model = cls(ckpt["vocab_size"], ckpt["embed"], ckpt["layers"],
                    ckpt.get("max_seq", 96), dropout,
                    d_state=ckpt.get("d_state", 16), n_scales=ckpt.get("n_scales", 2),
                    window=ckpt.get("window", 16), n_heads=ckpt.get("n_heads", 4),
                    expand=ckpt.get("expand", 1), qkv_rank=(ckpt.get("qkv_rank") or None),
                    use_engram=ckpt.get("use_engram", False),
                    engram_slots=ckpt.get("engram_slots", 1024),
                    use_hadamard=ckpt.get("use_hadamard", False),
                    shared_layers=ckpt.get("shared_layers", False),
                    kv_heads=ckpt.get("kv_heads"), use_mla=ckpt.get("use_mla", False),
                    kv_rank=ckpt.get("kv_rank", 0),
                    use_moe=ckpt.get("use_moe", False),
                    n_experts=ckpt.get("n_experts", 8),
                    moe_top_k=ckpt.get("moe_top_k", 2),
                    moe_ffn_mult=ckpt.get("moe_ffn_mult", 4),
                    use_route_gate=ckpt.get("use_route_gate", False),
                    frozen_state=ckpt.get("frozen_state", False),
                    state_bits=ckpt.get("state_bits", 8),
                    early_exit_layers=ckpt.get("early_exit_layers", []),
                    use_rope=ckpt.get("use_rope", False),
                    rope_theta=ckpt.get("rope_theta", 10000.0),
                    fuse_window=ckpt.get("fuse_window", False),
                    use_rwkv_cm=ckpt.get("use_rwkv_cm", False),
                    use_memory=ckpt.get("use_memory", False),
                    n_mem_static=ckpt.get("n_mem_static", 64),
                    n_mem_dyn=ckpt.get("n_mem_dyn", 64),
                    mem_stride=ckpt.get("mem_stride", 8),
                    n_mem_heads=ckpt.get("n_mem_heads", 4),
                    use_msm=ckpt.get("use_msm", False),
                    msm_blocks=ckpt.get("msm_blocks", 64),
                    msm_heads=ckpt.get("msm_heads", 4),
                    msm_chunk=ckpt.get("msm_chunk", 64),
                    use_ssm=ckpt.get("use_ssm", True),
                    use_window=ckpt.get("use_window", True),
                    use_neuromod=ckpt.get("use_neuromod", False),
                    use_pfc_gate=ckpt.get("use_pfc_gate", False))
        model.load_state_dict(ckpt["state_dict"])
        if device is not None:
            model = model.to(device)
        return model

    def _init_weights(self, num_layers):
        std = 0.02
        B.nn.init.normal_(self.tok_emb.weight, std=std)
        for blk in self.layers:
            s = std / (2 * num_layers) ** 0.5
            if hasattr(blk, "in_proj"):
                B.nn.init.normal_(blk.in_proj.weight, std=s)
            B.nn.init.normal_(blk.ssm.x_proj.weight, std=s)
            B.nn.init.normal_(blk.ssm.dt_proj.weight, std=s)
            if blk.qkv_rank > 0:
                B.nn.init.normal_(blk.q_down.weight, std=s)
                B.nn.init.normal_(blk.q_up.weight, std=s)
            else:
                B.nn.init.normal_(blk.q_proj.weight, std=s)
            if blk.use_mla:
                B.nn.init.normal_(blk.kv_down.weight, std=s)
                B.nn.init.normal_(blk.k_up.weight, std=s)
                B.nn.init.normal_(blk.v_up.weight, std=s)
            else:
                B.nn.init.normal_(blk.kv_proj.weight, std=s)
            if hasattr(blk, "out_proj"):
                B.nn.init.normal_(blk.out_proj.weight, std=s)
            if getattr(blk, "use_rwkv_cm", False):
                B.nn.init.normal_(blk.cm_r.weight, std=s)
                B.nn.init.normal_(blk.cm_k.weight, std=s)
                B.nn.init.normal_(blk.cm_v.weight, std=s)
            if getattr(blk, "memory", None) is not None:
                mem = blk.memory
                B.nn.init.normal_(mem.q_proj.weight, std=s)
                if mem.n_dyn > 0:
                    B.nn.init.normal_(mem.dyn_k.weight, std=s)
                    B.nn.init.normal_(mem.dyn_v.weight, std=s)
                # static_k/static_v 已在 MemorySlots.__init__ 用 normal_(std=0.02) 初始化
            if getattr(blk, "msm", None) is not None:
                B.nn.init.normal_(blk.msm.q_proj.weight, std=s)
                B.nn.init.normal_(blk.msm.k_proj.weight, std=s)
                B.nn.init.normal_(blk.msm.v_proj.weight, std=s)
                B.nn.init.normal_(blk.msm.gate_proj.weight, std=s)
                B.nn.init.zeros_(blk.msm.gate_proj.bias)
                B.nn.init.normal_(blk.msm.out.weight, std=s)
            # HadamardMix.d 保持 1（恒等起点）；Engram.table 已在 __init__ 初始化
        B.nn.init.normal_(self.out_head.weight, std=std)
        for head in self.early_heads.values():
            B.nn.init.normal_(head.weight, std=std)

    def _run_layers(self, x, with_exits, mod=None, caches=None, last_only=False):
        """逐层前向；with_exits=True 时收集每个早退层的 logits。

        mod：[4] 或 [B,4] 调质向量；None 时用 self._mod（由 set_neuromod 设置）。
        caches 非 None 时走并行 prefill：每层用 blk.prefill 并把状态写回 caches；
        last_only=True 时只对末位 token 做 ln_final + out_head（省 prefill 的输出投影）。
        """
        if mod is None:
            mod = self._mod
        h = self.tok_emb(x)   # Helix 无位置编码，多尺度衰减自带位置信息
        if self.engram is not None:
            h = h + self.engram(x)   # 哈希 n-gram 记忆补充静态知识
        exits = []
        # activation checkpointing：训练时重算每块前向以省显存（深模型/大 batch 用）
        use_ckpt = self.grad_checkpoint and self.training

        def _block(blk, h, idx):
            if caches is not None:
                return blk.prefill(h, caches[idx])
            if use_ckpt:
                return B.torch.utils.checkpoint.checkpoint(blk, h, mod, use_reentrant=False)
            return blk(h, mod)

        if self.shared_layers:
            blk = self.layers[0]
            for l in range(1, self.num_layers + 1):
                h = _block(blk, h, l - 1)
                if with_exits and l in self.early_exit_set:
                    exits.append(self.early_heads[str(l)](self.ln_final(h)))
        else:
            for l, blk in enumerate(self.layers, start=1):
                h = _block(blk, h, l - 1)
                if with_exits and l in self.early_exit_set:
                    exits.append(self.early_heads[str(l)](self.ln_final(h)))
        if last_only:
            h = h[:, -1:, :]
        h = self.ln_final(h)
        return self.out_head(h), exits

    def _can_parallel_prefill(self):
        """并行 prefill 的可用条件（不满足则回退逐 token，语义与数值都不变）。

        要求：无 engram / 无全局调质；每层 SSM 与窗口注意力都启用；不启用有状态
        附属模块（memory / msm / moe / neuromod）；SSM 走衰减路径（delta 的串行
        递推与 frozen_state 的低比特状态另有语义，保守回退）。
        """
        if self.engram is not None or self._mod is not None:
            return False
        for blk in self.layers:
            if not (blk.use_ssm and blk.use_window):
                return False
            if blk.memory is not None or blk.msm is not None:
                return False
            if blk.use_moe or blk.mod_scale is not None:
                return False
            if blk.ssm.delta or blk.ssm.frozen_state:
                return False
        return True

    def prefill(self, ids, caches):
        """整段 prefill：一次前向算出末位 logits [B,V]，并把各层状态写回 caches。

        与逐 token step 的唯一差别是数值舍入（分块 scan vs 单步递推，1e-5 级）；
        导出 SSM 终态与最近 window 个窗口 KV 后，后续 step 与纯逐 token 路径一致。
        不满足并行条件时自动回退逐 token，行为与 `prefill_logits` 默认路径相同。
        """
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        if not self._can_parallel_prefill():
            logits = None
            for t in range(ids.shape[1]):
                logits = self.step(ids[:, t], caches)
            return logits
        logits, _ = self._run_layers(ids, with_exits=False, caches=caches, last_only=True)
        return logits[:, -1]

    def set_neuromod(self, m):
        """设置当前调质向量（[4] 或 [B,4]）；None 恢复基线状态（不调制）。"""
        self._mod = m

    def forward(self, x, mod=None):
        logits, _ = self._run_layers(x, with_exits=False, mod=mod)
        return logits  # 独立输出头

    def forward_with_exits(self, x, mod=None):
        """返回 (最终 logits, 早退层 logits 列表)。EarlyRise 训练/推理用。"""
        return self._run_layers(x, with_exits=True, mod=mod)

    def create_cache(self, batch=1, device=None, dtype=None):
        """为增量解码分配每层缓存（SSM 状态 + 窗口 KV），返回 list（长度 num_layers）。"""
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else next(self.parameters()).dtype
        caches = []
        for l in range(self.num_layers):
            blk = self.layers[l] if not self.shared_layers else self.layers[0]
            D = blk.d_inner
            N = blk.ssm.d_state
            H = blk.n_heads
            hd = blk.head_dim
            W = blk.window
            cache = {
                "ssm": B.torch.zeros(batch, D, N, device=dev, dtype=dt),
                "k": B.torch.zeros(batch, H, W, hd, device=dev, dtype=dt),
                "v": B.torch.zeros(batch, H, W, hd, device=dev, dtype=dt),
                # 绝对位置按序列维护：合批解码时各序列可处于不同位置
                "pos": B.torch.zeros(batch, dtype=B.torch.long, device=dev),
            }
            mem = getattr(blk, "memory", None)
            if mem is not None and mem.n_dyn > 0:
                M = mem.n_dyn
                cache["mem_k"] = B.torch.zeros(batch, M, D, device=dev, dtype=dt)
                cache["mem_v"] = B.torch.zeros(batch, M, D, device=dev, dtype=dt)
                cache["mem_w"] = B.torch.zeros(batch, dtype=B.torch.long, device=dev)
                cache["mem_n"] = B.torch.zeros(batch, dtype=B.torch.long, device=dev)
            msm = getattr(blk, "msm", None)
            if msm is not None:
                cache.update(msm.init_state(batch, dev, dt))
            caches.append(cache)
        return caches

    def step(self, tok, caches):
        """单 token 前向（增量解码）：tok [B] 或 [B,1] -> logits [B, vocab]。

        需先用 create_cache() 建立 caches。engram 的 n-gram 依赖历史 token，
        通过 caches[0]['hist'] 传递（在 generate_incremental 中维护）。
        """
        logits, _ = self._step(tok, caches, with_exits=False)
        return logits

    def step_with_exits(self, tok, caches):
        """单 token 前向（增量），同时返回早退层 logits（EarlyRise 增量解码用）。

        返回 (final_logits [B,vocab], exits [list of [B,vocab]])，早退层按层号升序。
        """
        return self._step(tok, caches, with_exits=True)

    def _step(self, tok, caches, with_exits):
        if tok.dim() == 2:
            tok = tok.squeeze(1)
        x = self.tok_emb(tok)                          # [B, embed]
        if self.engram is not None:
            n_gram = self.engram.n_gram
            hist = caches[0].setdefault(
                "hist", B.torch.zeros(0, tok.size(0), dtype=B.torch.long, device=tok.device))
            window = B.torch.cat([hist, tok.unsqueeze(0)], dim=0)[-n_gram:]   # [<=n_gram, B]
            e = self.engram(window.transpose(0, 1))    # [B, <=n_gram, embed]
            x = x + e[:, -1, :]
            caches[0]["hist"] = window
        # 增量解码：把当前调质向量放进每层 cache，供 block.step 使用
        if self._mod is not None:
            for c in caches:
                c["mod"] = self._mod
        h = x
        exits = []
        # τScope（韬镜）逐层计时：tau_timers 非 None 时累计每层耗时（默认关闭）
        timers = getattr(self, "tau_timers", None)
        if self.shared_layers:
            blk = self.layers[0]
            for l in range(1, self.num_layers + 1):
                t0 = time.perf_counter() if timers is not None else 0.0
                h, _ = blk.step(h, caches[l - 1])
                if timers is not None:
                    key = f"layer{l}"
                    timers[key] = timers.get(key, 0.0) + time.perf_counter() - t0
                if with_exits and l in self.early_exit_set:
                    exits.append(self.early_heads[str(l)](self.ln_final(h)))
        else:
            for l, blk in enumerate(self.layers, start=1):
                t0 = time.perf_counter() if timers is not None else 0.0
                h, _ = blk.step(h, caches[l - 1])
                if timers is not None:
                    key = f"layer{l}"
                    timers[key] = timers.get(key, 0.0) + time.perf_counter() - t0
                if with_exits and l in self.early_exit_set:
                    exits.append(self.early_heads[str(l)](self.ln_final(h)))
        if timers is not None:
            t0 = time.perf_counter()
        h = self.ln_final(h)
        out = self.out_head(h)
        if timers is not None:
            timers["out_head"] = timers.get("out_head", 0.0) + time.perf_counter() - t0
        return out, exits

    def encode(self, tokens, pool="mean"):
        """把 token 序列编码成语义向量（用于 RAG 向量检索）。

        tokens: [B, L] token id 张量（已截断到 max_seq 内）
        pool: "mean"（平均池化，序列级语义）| "last"（末 token 语义）
        返回: [B, embed]
        """
        h = self.tok_emb(tokens)
        if self.engram is not None:
            h = h + self.engram(tokens)
        if self.shared_layers:
            blk = self.layers[0]
            for _ in range(self.num_layers):
                h = blk(h)
        else:
            for blk in self.layers:
                h = blk(h)
        h = self.ln_final(h)
        if pool == "mean":
            return h.mean(dim=1)
        if pool == "last":
            return h[:, -1, :]
        return h
