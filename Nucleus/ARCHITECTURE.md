# Nucleus / Helix 框架设计说明

> 本文档是框架的长期设计备忘（架构定位、技术选型、按需开启策略）。随架构演进持续更新。

## 配套文档

框架级约定与训练范式沉淀在 `docs/` 目录，与本文档互为补充：

- [docs/naming.md](docs/naming.md) —— 模型命名规范（基本粒子隐喻规模档位）。
- [docs/pretraining.md](docs/pretraining.md) —— 预训练及其重要性（预训练 vs SFT、三阶段实践）。
- [docs/world_model.md](docs/world_model.md) —— 世界模型与 NucleusWorld（JEPA + SIGReg，详见第 18 节）。
- [docs/hippocampus.md](docs/hippocampus.md) —— 海马体：外部记忆 + 自动升降权（详见第 10 节）。
- [docs/lens.md](docs/lens.md) / [docs/prism.md](docs/prism.md) / [docs/photon.md](docs/photon.md) / [docs/wave.md](docs/wave.md) —— 多模态与生成四件套（详见第 11 节）。

## 1. 定位与设计理念

Nucleus 是一条**省算力大模型**路线，核心目标不是"小模型"，而是"用更少的算力达到更高的能力"。**ESP32 / MCU 不是框架目标**，只是这条路线上的一个极致省算力验证平台（用来验证"极小模型也能跑通训练 / 导出 / 量化 / 推理全链路"）。

- **现在**：极小模型（~1M 参数）验证训练 / 导出 / 量化 / 推理内核全链路（ESP32-C3 是当前验证载体之一）。
- **未来**：横向扩展到更大的 Helix（embed↑ / layers↑），并逐层叠加 MoE、MLA 等省算力技术。

三条必须记住的设计判断（已通过调研 + 实验验证）：

1. **架构省不了参数量，能力由「参数量 × 数据量」决定。** SSM / Mamba / Helix 相比 Transformer 的收益是**长序列推理 O(n) vs O(n²)**，不是"同样能力用更少参数"。Helix 能跑在 MCU 上，靠的是参数量小，不是架构魔法。
2. **省算力技术是「按规模分层」的，不是都堆上去。** 小模型该用蒸馏 / 权重共享 / 查表记忆；大模型才用 MoE / MLA / GQA。见第 4 节策略表。
3. **短序列（max_seq=96）下 SSM 的省算力优势体现不出来。** 96² = 9216 太小，架构省算力只有在几万 token 长上下文才有意义。当前闲聊场景真正决定质量的是数据 + 蒸馏。

## 2. 架构总览

```
HelixLM
 └─ tok_emb (vocab × embed)              # 无位置编码
 └─ [可选] Engram 哈希 n-gram 查表        # 静态知识从权重移到 gather
 └─ HelixBlock × N                        # 核心残差块
     ├─ LayerNorm
     ├─ in_proj → (x_in, z)               # 双通路输入 + 门控
     ├─ 全局通路：HelixSSM                 # 多尺度选择性状态空间，O(T) 无 KV cache
     ├─ 局部通路：窗口注意力               # 最近 window 个 token 精确 softmax 召回
     ├─ 门控融合：(y_global + y_local) · silu(z)
     ├─ [可选] MoE 稀疏专家通道混合
     └─ out_proj / HadamardMix
 └─ ln_final
 └─ out_head (embed × vocab)              # 独立输出头（不权重绑定）
```

Helix 骨干 = SSM 全局通路 + 窗口注意力局部通路 + SiLU 门控融合，取线性注意力 / RWKV / Mamba 三者之长。

## 3. 省算力技术全景

| 技术 | 省什么 | 状态 | 适用规模 |
|---|---|---|---|
| **SSM / 线性注意力**（Helix 骨干） | 长序列算力 O(n) | ✅ 已实现 | 长上下文 |
| **蒸馏** `--teacher` | 部署参数量 | ✅ 已实现 | 小模型 |
| **GQA** `--kv-heads` | KV 计算 + KV cache | ✅ 已实现 | 全规模 |
| **MLA** `--mla --kv-rank` | KV 参数 + KV cache | ✅ 已实现 | 大模型 |
| **MoE** `--moe` | 激活算力（总参数膨胀） | ✅ 已实现 | 大模型 |
| **SwiftWindow**（分块窗口注意力） | 窗口注意力 O(T²)→O(T·W) | ✅ 已实现 | 全规模 |
| **RouteGate** `--route-gate`（MoD） | token 级跳过全局通路 | ✅ 已实现（软门控） | 全规模 |
| **Engram 查表记忆** `--engram` | matmul FLOPs | ✅ 已实现 | 小模型 |
| **Hadamard 通道混合** `--hadamard` | 投影参数 | ✅ 已实现 | 小模型 |
| **跨层权重共享** `--shared-layers` | 层参数 | ✅ 已实现 | 小模型 |
| **QAT 训练即量化** `--qat` | 存储精度 | ✅ 已实现 | 全规模 |
| **SilentDash** `--silent-dash`（投机采样 + Engram 草稿） | 解码步数 | ✅ 已实现（推理端） | MCU 部署 |
| **FrozenState** `--frozen-state --state-bits`（SSM 状态低精度） | 递推状态访存 | ✅ 已实现（训练即校准） | MCU 部署 |
| **EarlyRise** `--early-rise`（自适应层深） | 简单 token 跳过深层 | ✅ 已实现（早退头 + 推理） | 闲聊短句 |
| **GearAlign**（MoE 专家重排） | 路由 gather/scatter 绕路 | ✅ 已实现 | 大 MoE |
| **ColdPack** `ExpertTierStore(disk_bits=N)`（Disk 冷专家打包） | 磁盘读字节 | ✅ 已实现（显式开关，默认关） | 全规模 |
| **τScope**（韬镜，`tau.py`） | 统一 τ 度量（时延×搬运×瓶颈） | ✅ 已实现 | 全规模 |
| FlashAttention / PagedAttention | 注意力 IO / KV 管理 | ⬜ 推理引擎层，未做 | 服务端 |
| 稀疏注意力（MSA / SeerAttention） | 长上下文注意力算力 | ⬜ 未来方向 | 超大上下文 |
| **Delta Rule 状态演化**（门控 delta rule，主动编辑记忆） | 长程精确召回（替代纯衰减） | ⚠️ POC 已验证：与选择性衰减打平，暂不引入 | 中程记忆 |

## 4. 按需开启策略（核心）

**原则：小模型省「参数个数」，大模型省「激活算力」，两者目标不同，开关不能乱开。**

### 小模型路线（当前，~1M，省算力小模型）
目标：在极小内存下塞进尽可能多的能力 → 省参数、省 FLOPs。

```bash
# 基础：低秩 Q + 蒸馏 + 跨层共享 + 查表记忆
python Nucleus/train.py --backbone helix \
  --data dataset/train_mixed.csv --vocab 2200 --embed 128 --layers 4 \
  --shared-layers --engram --engram-slots 1024 \
  --teacher models/teacher.pt --kd-alpha 0.5 --kd-temp 4.0 \
  --save models/helix_small.pt
```

| 开关 | 预期收益 | 代价 |
|---|---|---|
| `--teacher` 蒸馏 | 同参数量质量明显提升（已验证 val 3.26→2.97） | 需先训大 teacher |
| `--shared-layers` | 层参数 ÷ layers（-34%） | 表达力下降 |
| `--engram` | 静态知识零 matmul | 少量查表内存 |
| `--hadamard` | 通道投影参数 n²→n | 仅 embed=2 的幂时生效 |
| `--kv-heads 2` | KV 计算减半（实测 1.10M→1.04M） | 注意力精度略降 |

### 大模型路线（未来，1B+）
目标：大参数量但少激活算力 → 省激活 FLOPs。

```bash
python Nucleus/train.py --backbone helix \
  --data dataset/large.csv --vocab 32000 --embed 1024 --layers 24 \
  --n-heads 16 --kv-heads 2 --mla --kv-rank 128 \
  --moe --n-experts 8 --moe-top-k 2 \
  --save models/helix_large.pt
```

| 开关 | 预期收益 | 说明 |
|---|---|---|
| `--mla --kv-rank` | KV cache 压缩到 latent（DeepSeek 核心） | 长上下文内存瓶颈 |
| `--kv-heads` GQA | KV head 数减少 | 通用省 KV |
| `--moe --n-experts --moe-top-k` | 总参数膨胀、激活不变 | 横向扩知识容量 |

## 5. 各开关技术细节

### GQA（Grouped Query Attention）
KV head 数 `<` Q head 数，每组 `n_heads/kv_heads` 个 query head 共享同一组 K/V。省 KV 投影参数和 KV cache，注意力精度损失极小（NVIDIA 实测 decode 吞吐显著提升）。

### MLA（Multi-head Latent Attention）
K、V 不直接投影，而是先压到一个低秩 latent `c`（`kv_down`），再从 `c` 展开 K/V（`k_up` / `v_up`）。推理时只缓存低维 `c`，KV cache 缩小到 ~1/rank。是 DeepSeek-V2/V3 长上下文省钱的关键。注意：Helix 短序列下收益主要体现在**省 KV 参数**，而非 KV cache。

### MoE（Mixture of Experts）
通道混合（out_proj 前）拆成 `n_experts` 个专家 FFN，router 为每个 token 选 top-k 个专家稀疏激活。总参数 = `n_experts × FFN`（横向扩知识），激活参数 = `top_k × FFN`（省算力）。只提升知识容量，不提升单 token 推理深度。

### SwiftWindow（分块窗口注意力）
原窗口注意力用 `einsum` 算完整 [B,H,T,T] 的 scores 矩阵再 mask，是 O(T²)。SwiftWindow 用 `pad + unfold` 构造带状 K/V，scores 直接是 [B,H,T,W]（W=window），把复杂度降到 **O(T·W)**。已验证与 naive 实现数值对齐（误差 ~1e-7）。长序列下收益巨大（T=8192/W=16 时 scores 缩小 512 倍）。

### RouteGate（MoD，Mixture-of-Depths）
给每个 HelixBlock 加一个轻量门控 `sigmoid(Linear(embed,1))`，预测每个 token 是否需要完整全局通路。训练时用 soft 门控加权输出（低信息 token 的 SSM+注意力贡献被衰减，端到端可微）；推理时可转硬门控 `g>0.5` 跳过 SSM 递推，省 O(d_inner·d_state) 算力。`--route-gate` 开启。

### 蒸馏（Knowledge Distillation）
`loss = α·CE + (1-α)·KL(student/T ‖ teacher/T)·T²`。用大 teacher 的软标签平滑小学生的分布，同体积下质量提升。是当前小模型路线的核心武器。

## 6. 兼容性说明

- 为支持 GQA（Q / KV 的 head 数必须不同），`qkv_rank` 的语义从「QKV 联合低秩」改为「仅 Q 投影低秩」，KV 投影独立。因此**旧 checkpoint（v1 / teacher / v1_kd）的 `q_up` 形状不兼容**，无法直接加载为新结构的 teacher。
- 默认配置（无新开关）参数量从 1,040,648 变为 1,106,184（+6%，因 KV 从低秩变 full rank），可用 `--kv-heads 2` 抵消回 1,040,648。
- 新开关全部带默认值，不影响 `rwkv / mamba / linear_attn` 其他骨干。

## 7. 实测参数量（embed=128, layers=4, vocab=2200）

| 配置 | 参数量 |
|---|---|
| default（Q 低秩） | 1,106,184 |
| `--kv-heads 2` | 1,040,648 |
| `--mla` | 1,073,416 |
| `--mla --kv-heads 2` | 1,007,880 |
| `--moe --n-experts 8 --moe-top-k 2` | 5,304,584 |
| `--moe --n-experts 4 --moe-top-k 1` | 3,205,384 |
| 组合（kv2 + mla + moe e4 k2） | 3,107,080 |

## 8. 自创命名（原创技术）

Helix 框架的原创省算力设计，统一自创命名（中文名 + 英文名）：

| 命名 | 技术 | 一句话 |
|---|---|---|
| **SwiftWindow** | 分块窗口注意力 | 窗口快速滑动，注意力矩阵 O(T²)→O(T·W) |
| **RouteGate** | MoD 跳过门控 | 每个 token 自己"择路"，低信息 token 跳过全局通路 |
| **SilentDash** | 投机采样 + Engram 草稿 | "衔枚疾走"，草稿静默快速推进，主模型一次验证 |
| **FrozenState** | SSM 状态低精度 | 递推状态"凝缩"到低比特，省 MCU 访存 |
| **EarlyRise** | 自适应层深 | 简单 token 浅层"早出"，省深层计算 |
| **τScope** | 统一 τ 度量 | "韬镜"，用 τ=RC 一把尺子量时延、搬运与瓶颈 |
| **GearAlign** | MoE 专家重排 | "齿对齐"，路由后按专家重排，接口不绕路 |
| **ColdPack** | Disk 冷专家打包 | "冷打包"，冷专家低比特存盘，字节减半 |

其中 **SwiftWindow、RouteGate、SilentDash、FrozenState、EarlyRise** 均已实现；推理端已落地 SilentDash（`nucleus/text/decode.py`）与 EarlyRise 早退解码，FrozenState 在 SSM 分块 scan 中训练即校准。

C++ 推理内核（`nucleus/text/helix_inference.h`）与导出脚本（`export_helix.py`）已同步以下新开关：

- `export_helix.py`：结构感知导出，识别 Q 投影（`q_proj` 全秩 / `q_down`+`q_up` 低秩）、KV 投影（`kv_proj`，GQA 按 `kv_heads` 拆分）、RouteGate、FrozenState；对旧版 QKV 联合低秩结构、MLA、MoE、EarlyRise 显式报错（避免静默导出错误数据）。
- `helix_inference.h`：`windowAttn` 改为 Q/KV 拆分 + GQA（KV cache 按 `HELIX_KV_HEADS` 分配）、`ssmStep` 加 FrozenState 低比特量化、`helixLayer` 加 RouteGate 软门控。
- 已通过 golden 验证：用「GQA(kv_heads=2) + RouteGate + 低秩 Q」最小模型导出 header，C++ 逐 token logits 与 PyTorch 参考逐 token logits 对齐到 float32 精度（max_abs_diff ≈ 2e-7，argmax 全一致）。

尚未落地到 C++ 推理端：MLA（`--mla`）、MoE（`--moe`）、EarlyRise（`--early-rise`）——这三者在导出时会被明确拒绝，需后续在 `helix_inference.h` 中补充对应算子。

## 9. τ 度量理论（韬定律映射）

借鉴芯片学韬定律（τ = RC，以「时间缩微」替代「几何缩微」），Nucleus 用单一 τ 尺子贯穿全栈评测，取代「参数量」这个旧尺子——不再问谁的参数更多，而问谁的端到端 τ 更小：

| 芯片概念 | 韬定律含义 | Nucleus 对应 |
|---|---|---|
| 元件（晶体管） | 不是优化目标 | 参数（权重），不该是唯一目标 |
| 走线/互连 | 关键路径延迟来源 | 权重加载、激活搬运、KV/状态访问 |
| R（电阻） | 数据搬运的阻力 | 带宽/访存延迟（内存墙） |
| C（电容） | 要搬运的量 | 权重字节、激活大小、状态字节 |
| 逻辑折叠 | 缩短走线，相关逻辑放近 | 多级存储、算子融合、局部性 |
| Gear Ratio<3 | 接口对齐，少绕路 | 数据布局与计算对齐（GearAlign） |
| 灵衢总线 | 统一内存编址 | ExpertTierStore 透明分层（演进方向） |

核心判断：

1. **降 τ 有两条正交的路**：降 R（多级存储让数据离计算更近）与降 C（量化/稀疏/融合减少搬运字节），二者互补而非二选一——ColdPack 即 R×C 协同（冷专家既流式分层又低比特存盘）。
2. **优化关键路径而非平均路径**：τ 度量必须回答「哪一步最慢」。实测（`bench_tau.py`）已给出第一版反直觉结论：GPU 上小模型增量解码的动态关键路径是**层堆栈的 kernel 启动开销**（每层 ~1.3ms），而非静态 C 最大的 out_head（0.11ms）——瓶颈在「接口阻力」而非数据量，与 Gear Ratio 的判断同向。
3. **每 token τ = max(算力时间, 搬运时间)**；SilentDash/EarlyRise 不降单次 τ，而是减少 τ 的支付次数（对应芯片的投机执行/短路求值）。
4. **静态 C 口径**：串行 B=1 解码时，out_head 与每层权重全量参与 matmul（全量读），tok_emb 每 token 只读一行——vocab 越大的文本模型，out_head 的 C 占比越高（vocab 越小 τ 越小，ByteVocab 代码模型即此判断的实例）。

度量工具：`nucleus/text/tau.py`（τScope：`model_bytes` / `per_token_c` / `bottleneck` / `measure_tau_token` / `report`）+ `bench_tau.py`（CLI），逐层计时经 `HelixLM.tau_timers` 钩子实现（默认关闭零开销）。

## 10. 记忆体系（三层记忆：memory / rag / mneme）

记忆不是模型的附属，而是省算力的一条独立路线：把「会反复用到的信息」从权重里外置，主干（HelixLM）只负责「理解 + 组织」，事实性 / 关系性 / 情绪性记忆按算力分层存放。这对应 τ 度量里「降 R」的路线——让数据离计算更近（多级存储），而不是每次都用 FLOPs 重算。

三层记忆，按算力由低到高：

| 层 | 模块 | 存储 | 检索 | 遗忘 | 来源 |
|---|---|---|---|---|---|
| 端侧轻量 | `memory.py` | 本地 JSON | 字符 n-gram（Jaccard） | 重要性×新近度×频率 | 无 |
| 主机语义 | `rag.py` | 向量库（内存） | HelixLM 向量余弦 | 无 | 无 |
| 语义记忆 | `mneme.py` | JSON（可含向量） | 语义向量 + 关系过滤 | 重要性×新近度×(1+情绪) | 有 |

`mneme.py`（Mnemosyne 记忆女神词根）合并前两层的「衰减/重要性/淘汰」与「语义向量」，再补上三个语义维度：

- **关系**（`PersonModel`）：每个对话对象的熟悉 / 信任 / 依恋 / 预期 / 边界；派生量（重要度 `significance`、分离代价 `loss_cost`）用**几何平均**实时计算、不存字段——保留「关系→依恋→重要→分离痛」的因果链结构，但参数不手调。
- **情绪**（`emotion`）：每条记忆的情绪残留，检索时以 `(1+emotion)` 增强。
- **来源**（`source`）：`remembered` / `reconstructed` / `inferred` 三态，区分「记得 / 重建 / 脑补」，抗幻觉。

核心设计原则（与「手调权重」路线相反）：

1. **乘法组合而非加权求和**：检索分 = `sim × importance × recency × (1+emotion)`，各维度是合取关系，天然免调参，不出现 0.40/0.35 这类手调系数。
2. **派生量几何平均**：任一维度为 0 则整体为 0（完全不信任 → 重要度=0 → 分离代价=0）。
3. **纯 Python 不依赖 torch**：可独立运行（端侧可复用）；语义向量由外部 `embed_fn` 提供，未提供时自动降级字符 n-gram。

### 海马体：外部记忆 + 自动升降权

三层记忆缺的是「回忆结果能反写记忆」的闭环（Hebbian）——「没有海马体就学不会经验」的病灶不是「存」，而是「存进去就静态查字典，不随使用变强变弱」。`hippocampus.py` 在 `mneme.py` 评分之上补一条反馈闭环：`recall()` 检索 + `reinforce(memory_id, adopted)` 反馈，用「惊奇度（世界模型预测误差）+ 采纳 / 未采纳」驱动自动升权，用「时间衰减 + 召回未采纳 + 冲突」驱动降权。皮层工作记忆 = HelixSSM 状态，海马体长期记忆 = 本模块，按 CLS 双系统记忆理论分工。详见 [docs/hippocampus.md](docs/hippocampus.md)。

## 11. 多模态与生成架构（NucleusLens / NucleusPrism / NucleusPhoton / NucleusWave）

Helix 的省算力路线不止语言。把「SSM 双向扫描 + 连续 token」同一套底座复用到视觉与生成，形成四件套：

| 模块 | 命名 | 职责 | 对应「光」的角色 | 详细文档 |
|---|---|---|---|---|
| `multimodal/lens.py` | NucleusLens（透镜） | 双向 SSM 视觉编码器 | 眼睛 | [docs/lens.md](docs/lens.md) |
| `multimodal/prism.py` | NucleusPrism（棱镜） | 多模态视觉-语言理解 | 分光（理解） | [docs/prism.md](docs/prism.md) |
| `image/photon.py` | NucleusPhoton（光子） | 生图（静态帧） | 合光·粒子性 | [docs/photon.md](docs/photon.md) |
| `video/wave.py` | NucleusWave（波） | 生视频（运动序列） | 合光·波动性 | [docs/wave.md](docs/wave.md) |

命名呼应光的**波粒二象性**（NucleusPhoton 粒子 / NucleusWave 波动），与 Nucleus（原子核）同属物理域。

### 核心设计判断

1. **去 VAE / 去 VQ，回自回归连续 token**。FlowTok / V²Flow 证明图像可压成连续 token 序列直接序列建模，无需 VQ 离散化；NextStep-1 证明自回归主干 + 连续 token 是可行的省算力生图路线。这与 HelixLM 自回归天生同源——不需要外挂潜空间扩散。
2. **视觉用双向 SSM 而非注意力**。图像是 2D、视频是 3D，MambaSSM 是 1D 序列模型，flatten 会丢结构；用「前向 + 反向各扫一次」补偿（Vim 思路），复用 `MambaSSM` 与 `associative_scan`，把 ViT 的 O(N²) 注意力降到 O(N)。同参数量下长序列 / 高分辨率更省显存。
3. **NucleusPrism 复用 HelixLM 主干，不另起炉灶**。视觉 token 经 Projector 对齐到 HelixLM 的 embed 维度后，直接走 `layers / ln_final / out_head`，只绕过 `tok_emb`（视觉 token 已由 projector 得到 embedding）。

### 结构总览

```
NucleusPrism（理解）:   NucleusLens → Projector → HelixLM          # [B,1+N+T,vocab]，视觉 token 作条件前缀
NucleusPhoton（生图）:   PatchEncoder → BiSSM×N → PatchDecoder    # 连续 token 重建闭环 MSE
NucleusWave（生视频）:   PatchEncoder3D → BiSSM×N → PatchDecoder3D # 时空连续 token 重建闭环
```

四个模块的实现细节、关键类、参数、自检结果与下一步，见各自独立文档（上表「详细文档」列）：

- [docs/lens.md](docs/lens.md) —— NucleusLens：`BiSSM`（`ssm(x) + ssm(x.flip).flip` 双向扫描）、BiSSMBlock、NucleusLens 编码器。
- [docs/prism.md](docs/prism.md) —— NucleusPrism：Projector（2 层 MLP）+ 复用 HelixLM 主干 + 两阶段训练规划。
- [docs/photon.md](docs/photon.md) —— NucleusPhoton：PatchEncoder/Decoder + BiSSM 重建闭环，生图。
- [docs/wave.md](docs/wave.md) —— NucleusWave：PatchEncoder3D/Decoder3D + BiSSM 时空重建闭环，生视频。

### 当前状态

四个模块骨架 + forward 自检均已通过（形状 / 梯度回传 / 参数量，详见各模块文档）。**尚未完成**（骨架之后的下一步）：NucleusPrism 两阶段训练入口（对齐 / 多模态 SFT）、NucleusPhoton/NucleusWave 的自回归生成头 + flow matching、真实图文 / 视频数据接入。

## 12. 数据策略（省算力小模型训练集）

### 结论：数据质量 > 数据数量

`dataset/esp32_train_v5.csv` 由 `train_super_aug.csv`（76,954 条）清洗而来，最终 **22,684 条**。对 ~1M 小模型（embed=128, layers=4），这个量级远好于原始 7.7 万条脏数据——小模型容量有限，喂太多超长 / 重复 / 污染样本会稀释掉那几千条手工精调的人设样本。**之前生成质量差不是「数据不够」，恰恰是「数据太多太杂」。**

### 原始数据的问题（76,954 条）

| 问题 | 数量 | 影响 |
|---|---|---|
| 超长输出（251-500 字符） | 28,786（37%） | 小模型学不会，纯占容量 |
| 重复 input | 22,601（29%） | 冗余 |
| 输出是问句（反向任务） | ~1,900 | 让模型把「问题」当「答案」 |
| 输出以标点开头 | 1,427 | 直接导致「！你好」「，首都」 |
| 身份类答案 33 种互相矛盾 | 55 条样本 | 直接导致「你叫什么」答非所问 |

### 清洗规则（`build_esp32_train.py`）

1. **去重**：input 归一化（去空白）后去重，首次优先。
2. **去反向任务**：output 以 `?`/`？` 结尾（含引号包裹）的样本删除。
3. **修复开头标点**：剥离 output 开头的标点（「！你好」→「你好」）。
4. **过滤超长**：output > 100 字符删除（小模型容量上限）。
5. **过滤过短**：output < 2 字符删除。
6. **去模板占位符**：output 含 `[你的名字]`/`[姓名]` 删除。
7. **统一人设**：身份问句（你是谁 / 你叫什么 / 你的名字 / 你叫啥 / 你是什么）的答案统一为 `我是Cloumi，你的轻量级AI助手。`；来源类（你是谁训练的 / 创造的）、设备类（你是什么芯片 / 设备）保持不动。

### 数据构成与补充方向

- 常识事实（首都、日期等确定性知识）**不塞训练集**，走 RAG / 规则兜底。
- 情绪安抚、日常寒暄的短对话多样性仍需人工补充。

## 13. 解码策略（推理端）

针对小模型生成质量，在 `train.py` 的 `generate` / `generate_incremental` 实现了以下推理端策略（零训练成本）：

| 策略 | 参数 | 作用 |
|---|---|---|
| **min-p 采样** | `min_p=0.05` | 阈值随模型置信度缩放（`p_max × min_p`），抑制低概率尾部 token 导致的重复 |
| **禁开头标点** | `ban_leading_punct=True` | 第一个生成 token 禁止是标点，消除「！你好」「，首都」 |
| **重复惩罚** | `rep_penalty=1.5` | 已生成 token 的 logits 降权，抑制贪心循环 |
| **温度** | `temperature` | `0` 为贪心，`>0` 采样 |
| **算术规则兜底** | `try_arith` | 正则匹配「数字 运算符 数字 等于几」，实时计算返回，不走模型（`nucleus/text/arith.py`） |

### min-p 采样

```
probs = softmax(logits / temperature)
threshold = probs.max() * min_p
probs[probs < threshold] = 0
probs /= probs.sum()          # 归一化后采样
```

比 top-p / top-k 在高温下更稳、更少重复（arXiv 2407.01082）。

### 已知局限

- **提前停止（EOS 偏急）**：贪心时句子常在中途吐 EOS。根源是训练数据里「答案短到一两个词就结束」的样本让模型学会了「尽快结束」。推理端救不了，需训练端 EOS debiasing（arXiv 2507.20077）。
- **事实错误**：首都答错等是知识缺失，靠 RAG 兜底，解码救不了。

## 14. ESP32-C3 部署验证记录（省算力路线的一个验证平台，非框架目标）

本节记录 1.1M student（`esp32_helix_v5_kd.pt`）部署到 ESP32-C3 开发板（天問 ESP32C3-PRO，单核 160MHz / 4MB Flash / 320KB SRAM）的完整过程与踩坑。

### 14.1 数据清理

部署前先清掉 `dataset/` 里早期低质量、数量极少的小实验文件，共 18 个：`focus` 系列 9 个（`focus15 / focus15v2 / focus15x3 / focus20 / focus30 / focus200 / focus300 / focus1500 / focus3000`）、`conversations` 系列 8 个（`conversations / conversations_zh / conversations_zh_clean / conversations_zh_expanded / conversations_zh_v2 / conversations_zh_backup` 及 `conversations.jsonl / conversations_zh.jsonl`）、`train_clean.csv`。这些是早期探索产物，已被 `esp32_train_v5.csv`（22,684 条，见 §12）取代。

### 14.2 分区与存储

- 默认 app 分区 1.31MB 装不下 1.1M INT8 权重，改用 `PartitionScheme=huge_app`（3MB No OTA）。
- 权重存 Flash `PROGMEM`，`pgm_read_byte/word/dword` 读取；RAM 激活池约 116KB，堆分配（`HxMemoryPool`）。

### 14.3 关键修复：旧 header 权重错位导致乱码

烧录后模型输出乱码（「你是谁」→「你好你好你好…」）。起初以为是缺重复惩罚，补上后仍乱码。最终用 golden 对齐定位到根因：**烧录用的 `helix_model_data.h` 是旧版导出、权重数据错位**（旧数据与 PyTorch golden 对比 argmax 一致率仅 5%、max_abs_diff 达 16.13）。

重新用 `export_helix.py --ckpt models/esp32_helix_v5_kd.pt --bits 8` 导出后，golden 对齐 argmax 一致率 100%、max_abs_diff 0.000021，输出质量恢复。教训：**header 文件大小相同不能作为正确性判据（新旧均为 3.59MB），必须用 golden 对齐验证内容。**

### 14.4 C 内核补重复惩罚

`helix_inference.h` 原缺失重复惩罚，导致输出「你好你好你好」循环。按 PyTorch 端 `rep_penalty=1.5` 逻辑补齐：新增 `gen_history` 历史与 `rep_penalty` 成员，`sampleToken()` 开头对已生成 token 的 logits 降权（`<0` 乘、`>0` 除），生成后记录历史、`resetState()` 清空。

### 14.5 算术规则兜底移植到 C 内核

PyTorch 端 `nucleus/text/arith.py` 已有规则兜底（§13），但 ESP32 C 端缺失。新增 `Cloumi-Text-Helix/arith_rule.h`：纯 C++（仅依赖 `<stdint.h>/<string.h>/<stdio.h>`，无 Arduino 依赖），提供 `arith::try_arith(const char*)`，语义与 Python 端完全对齐：

- 数字：阿拉伯 0-99 与中文（零一二两三四五六七八九十，含「十」的 `tens×10+ones` 规则）。
- 运算符：`加/减/乘/除/乘以/除以` 与符号 `+ - * × ÷`（多字「乘以/除以」优先于「乘/除」匹配）。
- 尾部：`等于/等於/是/得` + `几/多少`。
- 答案格式：`"a加b等于c。"` / `"a除以b等于q余r。"`；除数为 0 不命中，交回模型。

匹配采用 UTF-8 字节序列扫描（逐位置尝试 `数字 运算符 数字 等于 几/多少`），中文单字按 3 字节 `memcmp` 判定。集成方式：主循环 `CMD_TEXT_INPUT` 分支先 `arith::try_arith()` 命中即直接 `sendText` 返回，未命中才 `hx.infer()`。20 个用例（含中文数字、符号、除零、非算术句）在 PC 上 host 编译全部通过；用 `arduino-cli` 编译烧录后串口实测，5 个算术用例（含中文数字与符号）全部秒回正确（约 1.5s，远快于 60s 模型推理），除零问题正确交回模型、不崩溃。

### 14.6 当前瓶颈

ESP32-C3 单核 160MHz 下单句推理约 60 秒，是硬件极限；需换 ESP32-S3 或更小模型才能明显提速。算术问题经规则兜底可秒回，但闲聊类仍受限于算力。

### 14.7 工具链位置（arduino-cli）

本机 Arduino 编译/烧录使用便携版 arduino-cli，不依赖 IDE：

| 项 | 路径 |
|---|---|
| arduino-cli 可执行文件 | `g:\Cloumi\tools\arduino-cli\arduino-cli.exe`（v1.5.1） |
| 数据目录（packages / libraries） | `g:\Cloumi\tools\arduino-data` |
| 核心 | `esp32:esp32` 3.3.10（`packages/esp32/hardware/esp32/3.3.10`） |
| 库 | `arduino-data/libraries/`（Adafruit_GFX / Adafruit_SSD1306 / Adafruit_BusIO / U8g2） |

使用前需把数据目录与用户目录都指向 `arduino-data`（否则会落到被 360 重定向的 `Documents\Arduino` 并因权限报 Access denied）：

```powershell
$env:ARDUINO_DIRECTORIES_DATA = "g:\Cloumi\tools\arduino-data"
$env:ARDUINO_DIRECTORIES_USER = "g:\Cloumi\tools\arduino-data"
& "g:\Cloumi\tools\arduino-cli\arduino-cli.exe" compile `
    --fqbn "esp32:esp32:esp32c3:PartitionScheme=huge_app" `
    --build-path "g:\Cloumi\Cloumi-Text-Helix\build-cli" `
    "g:\Cloumi\Cloumi-Text-Helix"
& "g:\Cloumi\tools\arduino-cli\arduino-cli.exe" upload `
    --fqbn "esp32:esp32:esp32c3:PartitionScheme=huge_app" `
    --port COM5 --input-dir "g:\Cloumi\Cloumi-Text-Helix\build-cli"
```

注意：`lib install --zip-path` / `--git-url` 在 1.5 默认被禁用，需安装新库时直接从 `arduino-data/staging/libraries/` 手动解压到 `arduino-data/libraries/`（如本次的 U8g2）。串口设备为 `COM5`。

### 14.8 采样温度导致「效果变差」的排查与默认真贪心修复

**现象**：用 arduino-cli 重新编译烧录后，同样的模型、同样的问句效果明显变差——「你是谁」答非所问（「都是你自然的人。但我是AI助手…」）、「你好」出现乱码片段（「问ashi助手」）。

**排查**：先排除编译与数据——两次编译优化都是 `-Os`（`build.options.json` 一致），`helix_model_data.h` 维度宏与内容未变。定位到采样参数：重新烧录是干净重刷，固件回到代码默认 `temperature=0.6` + 温度退火 `1.0→0.3`，高温采样让 1.1M 小模型在前几个 token 就走偏；而之前「效果好」是用贪心（温度 0）测的。贪心重测确认：「你是谁」→「我是Cloumi，你的轻量级AI助手。…」、「你好」→「你好！谢谢。…」恢复正确，且与训练数据人设一致（数据没问题）。

**修复**（`helix_inference.h`，三处）：
1. 构造函数默认改为 `temperature=0.0f`、`anneal_enabled=false`。
2. `setTemperature()` 允许 0（原来 `t<0.01f` 会被钳到 0.01）。
3. `sampleToken()` 增加真贪心分支：`temperature<=0` 时直接选 logit 最大 token（argmax），不走 `esp_random` 采样（原 `0.01` 钳制下仍有采样随机性）。

**验证**：重新编译烧录后（仅代码扇区增量重刷、模型数据未变），默认参数下「你是谁」「你好」均正确开头、无乱码。

**剩余问题**：答案后仍有冗余续写（「…但是，您可以在网络上查找和」），因 `max_gen_tokens=32` 过长 + EOS 停止偏弱，属独立于采样的问题（与 §13「EOS 偏急」相反，此处是「EOS 偏晚」）。

### 14.9 句号早停去除续貂尾巴

针对 §14.8 的冗余续写，用「句号早停」温和处理（保留合理内容、只砍掉被 `max_gen_tokens` 截断的续貂）：`infer()` 生成循环里，当已生成 token 数 >= `HELIX_MIN_SENT_STOP`（12）且当前 token 是句号「。」（UTF-8 `E3 80 82`）时提前 `break`。短句（<12 token 内出现句号）不受影响，语义还通顺的内容保留。

实测效果（默认贪心 + 句号早停）：

| 问句 | 输出 | 耗时 |
|---|---|---|
| 你是谁 | 我是Cloumi，你的轻量级AI助手。 | 37.8s |
| 你好 | 你好！谢谢。我是一个人工智能助手，我不能为您提供帮助和支持。 | 54.1s |

相比未早停（约 59s），提前停止还省了生成 token 的时间。

## 15. 纯中文 Teacher 基座训练（HelixLM，2026-09-30）

从零训练一个中号纯中文 Teacher 基座（embed=256 / layers=8，6.3M），作为后续蒸馏、多模态（Prism）
与生图/生视频的底座。当前主攻「纯语言模型」方向，词表换成纯中文以压低 out_head 的 C 占比（§9 静态 C 口径）。

### 词表

`models/vocab_zh_cn.json`（vocab_size = 3849），由 `_build_zh_vocab.py` 生成：

- 4 个特殊符：`<pad>` `<unk>` `<sos>` `<eos>`
- 27 个中文标点：`。，、！？：；…～—·（）【】《》〈〉「」『』“”‘’`
- 63 个 ASCII：空格 + 数字 + 大小写字母
- 3755 个 GB2312 一级常用汉字

相比旧 teacher 词表（4623，含 456 个旧语料追加的多语言字符），去掉了非中文字符，中文语料 UNK 率更低。
`train.py` 已支持 `--vocab-file`（从零训练时显式加载词表文件）。

### 数据

`dataset/train_super_clean.csv`（53,596 条，中文为主）→ train 48,206 / val 5,356。output 中位约 139 字，
故取 `--max-seq 160`（能完整容纳约一半样本）。

### 训练命令（WSL2 ROCm，AMD RX 7650 GRE 8GB）

```bash
cd /mnt/g/Cloumi
/opt/rocm-env/bin/python Nucleus/train.py \
  --backbone helix \
  --vocab-file models/vocab_zh_cn.json \
  --data dataset/train_super_clean.csv \
  --embed 256 --layers 8 --max-seq 160 \
  --d-state 32 --n-scales 2 --window 16 --n-heads 4 --expand 1 \
  --batch 64 --epochs 10 \
  --save models/nucleus_helix_zh_base.pt
```

模型参数量 6,304,784。

> **显存/速度优化（2026-09-30 实测，8GB 卡；全程保持线性复杂度 O(T)，绝不引入 O(T²) 注意力）**：
> 1. **SSM 分块 scan 代数重排（关键，`helix.py::_ssm_chunked_scan`）**：原实现材料化 `[B,C,L,D,N]`
>    5D 中间张量（`bx`/`S_in`/`h_local`/`h`，batch64 时单个 1.7GB）。观察到 `y=Cv·h` 的 N 维
>    （d_state）只在和 Cv 点积时收缩、而 y 输出只有 D 维，故把 N 的收缩**提前**：
>    - 块内 `Cv·h_local → tril(Cv·Bvᵀ) @ (u·inv)`，`Cv·Bvᵀ` 是 `[L,L]`（L=16，远小于 L·D·N）；
>    - 块间 `Cv·(H·safe_in) → safe_in ⊙ (Cv@H)`。
>    数学严格等价（float64 误差 ~7e-14，零近似），显存降 ~6x、速度升 ~9x（scan 函数层面）。
> 2. 重排后**不再需要 `--ssm-ckpt`**（recompute 慢 ~3x）。无 ckpt 实测训练 step 峰值/耗时：
>    `B=32→3.0GB/288ms、B=48→4.4GB/398ms、B=64→5.8GB/538ms、B=80→7.2GB/687ms`，
>    吞吐 `B=48≈B=64≈119~121 samples/s`（最高），故取 **batch=64 无 ckpt**（峰值 5.8GB，8GB 内）。
>    对比最初 `ckpt B=64→43 samples/s`，吞吐提升 ~2.8x。
> 3. `--amp`（bf16）实测在该 ROCm 环境**未提速反略慢**，且无 ckpt 时仍 OOM，弃用。
> 4. `--fused`（串行递归 kernel）省显存但慢 ~2.4x，仅推理可用，训练弃用。
> 5. 窗口注意力保持 unfold（O(T·W)）、SSM 保持分块 scan（O(T)）——线性复杂度是本框架核心，
>    不可为省显存换成 O(T²) 全注意力（T 一长算力爆炸）。
> 另：**不要设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`**——ROCm 上会把 OOM 掩盖成
> `HIP error: invalid argument`（且已 deprecated），误导排查方向。

### WSL2 ROCm 环境

- 训练解释器：`/opt/rocm-env/bin/python`（Python 3.10.12，torch 2.9.1+rocm7.2.4）
- GPU：AMD Radeon RX 7650 GRE（gfx1102，8.53GB）
- `nucleus/text/backend.py` 自动适配：设 `HSA_ENABLE_DXG_DETECTION=1` + `HSA_OVERRIDE_GFX_VERSION=11.0.0`
  （gfx1102 伪装 gfx1100 走 `/dev/dxg`）后 `torch.cuda.is_available()=True`
- G 盘挂载为 `/mnt/g`，与 Windows 共享同一份文件
- 在 WSL 内用 nohup 后台训练会因实例关闭被杀，需以长驻前台进程方式运行（保持 WSL 实例存活）

### 相关修复（本次一并生效）

`A_log` 初始化修复（与 Prism 模态坍塌同源）：`mamba.py` 改 `A_log = log(1..d_state)`（S4D-real），
`helix.py` 改 `A_log = log(linspace(1, d_state, n_scales))`（多尺度），修复 SSM「有效记忆仅 ~1 步」的病根。
旧的 teacher / prism checkpoint 的 `A_log` 仍是短记忆值，需本次重训才能获得长记忆。

## 16. 显式思考（Reasoning）的设计判断（2026-10-02）

框架定位上**不做显式思考**：HelixLM 无 `<think>` 标签、无 reasoning RL（GRPO/PPO）、无 test-time compute 扩展；只保留训练数据里的隐式短 CoT（`gen_cot()` 程序化两步算术分步答案，教学「分步作答」格式）。这是有意的设计取舍，理由与 §1 判断 2「省算力技术按规模分层」同源。

### 规模门槛：显式思考是强「规模依赖」

收益随模型容量非线性增长，根因是「容量不够就学不会有效思考策略（验证/分解/回溯），只会复读 / 堆长度骗 reward（reward hacking）」：

| 规模 | 显式思考策略 |
|---|---|
| <100M（本项目 1.7M / 6.7M） | 不做思考，保持「快答 + try_arith 规则兜底」 |
| 0.5~1.5B | 蒸馏思考（R1-Distill 路线），不自己 RL |
| 7B~32B | RL 思考甜点区（GRPO + PRM 过程监督） |
| 70B+ | test-time compute（推理时多想一步） |

### 思考优化两大方向

核心矛盾：CoT 每步都要解码成 token → **「语言空间瓶颈」**（想越深 token 开销越大，且会 overthinking）。

- **增强效果（让思考更准）**：RL 算法（GRPO / RLVR / DAPO）、过程监督 PRM（给每步打分，优于只看结果的 ORM）、搜索（best-of-N / 树搜索）、蒸馏（对小模型性价比最高）。
- **减少占用（让思考更省）**分两派：
  - **A 派「省着用」**（不改架构、可外挂）：自适应预算 SAT（状态机 + 轻量 PRM 决定每步慢/正常/快/跳过）、TAB（多轮按轮分配预算，省 35~40% token）、反 overthinking 早停（思考长度与准确率是**倒 U 型**，早停即优化）。
  - **B 派「换地方想」**（latent reasoning，需专门训练 + 容量）：Coconut / CoLT / LTF，在连续 latent 空间思考、不解码成离散 token（CoLT 用 3 步 latent 完成推理，推理时间 -10.1× / 文本解码 -22.6×）。

### 结论

- 短期靠「少想」（自适应预算 / 早停），长期靠「换地方想」（latent space），两者都绕不开「模型先够大」。
- 本项目（1.7M / 6.7M 省算力小模型）：保持现状不碰思考；要思考走端云协同（难题丢云端 reasoning 模型），要本地端侧思考则需换 1.5B+ 模型跑 NPU。

## 17. 训练优化：避免陷入鞍点 / 局部最小值（2026-10-02）

### 核心判断

1. **高维网络里真正卡训练的，不是经典「局部最小值」，而是「鞍点 + 平坦区」。** 严格局部最小值（所有方向都上坡）在几百万维空间里很少见；鞍点梯度≈0 但有的方向是下坡，一阶方法易被「抵消」卡住。
2. **平坦最小值（flat minima）泛化好，尖锐最小值（sharp minima）泛化差。** 过参数化下存在大量 loss 几乎相同但泛化不同的解，关键是收敛到「平坦」而非「尖锐」。
3. **SGD 的各向异性噪声天然把模型推向平坦解**：噪声协方差与 Hessian 正相关（陡峭方向噪声大、平坦方向噪声小），等效于在 loss 上加了一个「偏好平坦」的正则项。
4. **可操作结论：`lr / batch` 比值越大 → 噪声越强 → 越倾向平坦最小值**（小 batch + 大 lr 泛化更好，与 §15 的 batch=64 选型同向）。

### 逃逸手段（按需）

| 层面 | 手段 | 作用 |
|---|---|---|
| 优化器 | Adam/AdamW（自适应 + 动量）；SGD+动量 | 动量穿越平坦区；后者噪声大、泛化好但慢 |
| 学习率 | warmup + cosine；**cyclic LR / warm restart**；ReduceLROnPlateau | 周期性抬 lr「再逃逸」；loss 停滞自动降 lr |
| 噪声注入 | 小 batch、dropout、label smoothing | 主动加噪，帮助逃逸 + 选平坦 |
| 诊断 | 监控梯度范数；区分「真卡」vs「慢降」 | 对症下药 |

（初始化 He/Xavier/正交、残差、pre-norm、梯度裁剪等已在 §2 架构中覆盖，不再重复。）

### 项目教训（优先级高于「调优化器」）

1. **loss 卡在高值，先查数据 / 冻结逻辑，再动优化器。** 历史「loss 卡死 7.0」是冻结权重 + 随机初始化新 embedding 行的 bug，不是优化问题。
2. **loss 下降 ≠ 训练健康。** 模态坍塌时 loss 单调降到 2.5，但看图说话与图片无关——语言先验足以压低 caption 的 CE，视觉没学进去。**防「方向错」比防「陷入局部最小值」更重要**，多模态要看「图间输出差异 / 视觉梯度范数」，不能只看 loss。

## 18. 世界模型与 Cloumi 的关联（2026-10-02）

### 世界模型现状

2026 年世界模型已分化为两个截然不同的分支：

| 分支 | 代表 | 本质 | 算力门槛 |
|---|---|---|---|
| 生成/模拟 | Genie 3、World Labs Atlas、NVIDIA Cosmos、Sora | 生成可交互 3D 世界 / 物理一致视频 | 巨量（万亿级参数 + 海量视频） |
| 理解/规划 | JEPA 系、DreamerV3、V-JEPA 2、DIAMOND | 学环境内部表征、预测后果、规划动作 | 相对小 |

资本高度集中在**生成分支**（World Labs 2026 融资超 12 亿美元），但那仍是「大模型 + 大数据 + 大算力」的游戏，与 Cloumi 路线无关。

**关键转折是 JEPA 小型化**：LeCun 团队的 LeWorldModel（LeWM）用 **15M 参数**、单 GPU 几小时训练、仅两个 loss term，就在 latent 空间编码出物理量（位置/速度/动力学）、能识别「物理上不可能的事件」，规划比 foundation world model 快 48×。这证明「世界模型不必然是大模型」，对 Cloumi 是外部背书。

### 对 Cloumi 的三个关键呼应

**1. 范式共鸣：Helix SSM 本质是「世界模型的种子」。** 世界模型核心 = 「用紧凑内部状态预测下一步」；Helix 的选择性 SSM（`decay = exp(dt·A)` 维护递推状态预测未来）天生如此。生视频的 Wave 模块就是微型世界模型雏形（时空预测）。

**2. JEPA 的「表征坍塌」= Cloumi 的「模态坍塌」，是同一个病。**

| | JEPA 表征坍塌 | Cloumi 模态坍塌 |
|---|---|---|
| 现象 | 一切输入映射到同一无意义表征，loss 归零但没学到东西 | 不看图、输出通用描述，loss 也降到 2.5 |
| 病根 | 预测 loss 学表征时走捷径 | 纯 next-token CE 太弱，语言先验就够压低 loss |
| 解法 | SIGReg 高斯正则（强制 latent 各向同性防坍缩） | image-text 对比损失（强制视觉可判别） |

**独立印证了「给 Prism 加 CLIP 式对比损失」的方向是对的**——「用预测/重建 loss 学表征会坍缩」是固有病，防坍缩正则 ≈ 对比损失。

**3. Helix SSM 是天然世界模型底座，但缺「动作」维度。** LeWM 输入 = 「观测 + 动作 → 预测下一状态」；Cloumi 目前只有文本/图像/视频，无「动作」。若未来做具身/规划，Helix 的 SSM 是现成 dynamics predictor，缺的是 action conditioning 与防坍缩监督设计。

### 务实判断

世界模型对当下（省算力小模型的对话 + 看图说话）是**远期方向，非优先任务**。但三个思想可直接落地：① 治模态坍塌（对比损失方向已被独立印证）；② Photon/Wave 演进走「紧凑 latent 预测」而非「像素级重建」；③ 长期若做具身，Helix SSM 是现成 dynamics 层。

**落地进展（2026-10-06）**：已按 LeWM 路线实现 POC 1 —— `nucleus/world/world.py`（NucleusWorld：NucleusLens 编码 + MLP predictor + SIGReg 防坍缩）+ `train_world.py`，自检通过（SIGReg 对坍缩分布 86× 区分、latent std 稳定不归零）。详见 [docs/world_model.md](docs/world_model.md)。

## 19. 架构演进：衰减记忆的机制局限与 Delta Rule 方向（2026-10-03 调研）

### 核心洞察：衰减记忆是「被动遗忘」，Delta Rule 是「主动编辑」

HelixSSM 递推 `h_t = exp(dt·a)·h_{t-1} + 写入` 本质是**乘性衰减 + 加性写入**：旧信息只能靠 exp 逐渐消融，无法被主动删除。无论把 A 初始化调多慢（长记忆通道）、加多少 dt_bias，都改变不了一个根本局限——**旧信息与新信息在状态里是「叠加」关系，无法精准替换**。

2025 年的 DeltaNet / Gated DeltaNet / RWKV-7 用 **delta rule** 把状态更新改为「先按 key 精准删除、再写入」：

```
S_t = w_t·S_{t-1}·(I - a_t·k_t·k_t^T) + v_t·k_t^T     # 可编辑黑板
```

这是「可编辑黑板」vs「只能衰减的墨水」的区别，是衰减记忆问题的机制级解（比调 A 初始化更根本），且仍保持 O(T) 线性复杂度。

### 业界混合架构共识（印证 Helix 方向）

- **Falcon-H1（TII, 2025）**：parallel hybrid——attention 与 Mamba-2 在同一 block 内并行相加、比例可调，正是 Helix「SSM + 窗口注意力并行相加」的结构。印证骨架方向正确，但业界用 Mamba-2（块并行）而非串行扫描。
- **DeltaNet / Gated DeltaNet / RWKV-7（2025）**：delta rule 主动编辑状态；RWKV-7 证明表达能力超 Transformer 的 TC⁰。
- **Titans（Google, 2025）**：神经长期记忆用「惊喜度」（loss 对输入的梯度）驱动写入，只重点记忆「违反预期」的事。

### 改进路线图（优先级）

1. **改进 A：SSM 块并行化**（治训练慢）——串行递归 → Mamba-2/SSD 式块并行，FLOPs 不变 O(T)，墙钟降 3~5×。
2. **改进 B：SSM 状态演化升级为门控 delta rule**（治长程召回的根本）——替代纯衰减，仍 O(T)。（⚠️ POC 已验证：现有选择性衰减已能覆盖记忆更新，见下方结论，优先级下调）
3. **改进 C：测 SSM 真实记忆拐点**（为 B 供数据）——passkey max-dist 拉到 1000 + 真实配置。
4. **可选：惊喜度门控写入**（Titans 思想）——记忆写入按信息量调制。

### Delta Rule 落地评估（关键约束）

裸用 delta rule 会让状态从 `[D, N=16]`（Mamba scalar×I）膨胀到 `[D, D]`（矩阵），大模型 D=1024 时 64 倍，吃掉 SSM「省显存」命根子。**必须按 head 拆分**（每 head 状态 `[d_k, d_k]`），状态量 = `D×d_k`，只涨 `d_k/16` 倍（d_k=64 时 4 倍），可控。

| 形态 | 状态形状 | 相对当前（N=16） |
|---|---|---|
| Mamba 衰减（现状） | [D, N] | 1× |
| 裸 delta rule | [D, D] | D/16 倍 |
| head 拆分 delta rule | [D, d_k] | d_k/16 倍 |

注意：delta rule 长程召回强于衰减，但仍是「线性记忆压缩」，超长程精确召回不如真注意力。定位是**中程（几百~几千 token）记忆升级**，短程靠窗口注意力、超长程靠稀疏全局注意力，分层记忆才是正确形态。

### 分层记忆协同：Engram 与 Delta Rule 的互补（2026-10-03）

Engram（哈希 n-gram 查表）与 Delta Rule 不重叠、天然互补，覆盖记忆的三个正交维度：

| 记忆层 | 类型 | 距离 | 机制 | 复杂度 |
|---|---|---|---|---|
| Engram 查表 | 静态 n-gram（固定搭配/惯用语） | 短（n_gram 个 token） | 哈希 gather | O(1) |
| Delta Rule SSM | 动态长程上下文（指代/顺序/可变关系） | 中~长（几百~几千） | 主动编辑状态（擦除+写入） | O(T) |
| 窗口注意力 | 短程精确召回 | 最近 window | 精确 softmax | O(T·W) |

**关键经济协同**：Delta Rule 的最大代价是状态从 `[D,N]` 涨到 `[D,d_k]`（head 拆分后 4 倍），而状态里有两类东西竞争容量——① 静态知识（固定搭配，本就不该进状态）② 动态上下文（才是状态该记的）。**让 Engram 把静态知识全外置后，Delta Rule 状态只需记动态上下文，容量需求下降 → `d_k` 可取更小（32 而非 64）→ 状态显存账从 4 倍压到 2 倍**。即：Engram 减负 → Delta Rule 减状态 → 减显存。

**边界注意**：Engram 只抓「短距离 token 组合」，Delta Rule 抓「长距离上下文」，天然分界清晰（短 vs 长）。风险是 Engram 哈希碰撞把错误静态值加进残差流、干扰 Delta Rule 正在编辑的动态状态——故 `n_slots` 要足够大，且 Engram 只在残差流入口加一次（当前 `h = h + engram(x)` 已如此），不要每层都插。

四者（Engram + Delta Rule + 窗口注意力 + 改进 A 块并行）都在省算力路线上，无一引入 O(T²)。

### POC 验证结论：delta rule 与选择性衰减打平（2026-10-03 实测）

在「记忆更新」任务上做了 delta vs 衰减的对照实验（`HELIX_DELTA=1` 开关，见 helix.py 的 `_delta_scan`）。关键发现：**即使把旧值 vo 与新值 vn 紧邻（d1=0）、且 vn 距 QUERY 超出窗口注意力（d2=20，强制走 SSM），衰减版依然 100% 更新、0% 误答旧值，与 delta 版打平。**

根因：Helix 不是朴素固定衰减，而是**选择性 SSM**（`dt = softplus(dt_proj(x))`，输入依赖）。模型可以在第二个 key 处学到「调大 dt → 旧状态快速衰减殆尽 → 近似擦除 vo」。输入依赖的 dt 本身提供了一个「软擦除」通道，等价实现了 delta rule 的显式 key 擦除，只是不显式、不精确。

结论：

1. delta rule 的独特优势在当前框架下体现不出，**暂不引入**——省掉 w_proj 与串行/并行化复杂度，保持架构简单。
2. `HELIX_DELTA=1` 实现保留在 helix.py 作为可选开关（默认关），供未来验证极端场景（同 key 多次连续覆盖累积、key 空间碰撞、超长程精确检索）时直接打开。
3. 改进 B 优先级下调：现有选择性衰减已覆盖「记忆更新」，delta rule 只在上述极端场景才可能拉开差距。

