# 世界模型（World Model）与 NucleusWorld

> 世界模型 = 「预测世界下一步会发生什么」，即用紧凑的内部状态预测环境演化。
> Cloumi 走 **JEPA 理解/规划分支**（省算力），用 NucleusLens 编码 + HelixSSM 预测 +
> SIGReg 防坍缩，做到最小可落地。对应 [ARCHITECTURE.md](../ARCHITECTURE.md) §18。

## 两大分支与取舍

| 分支 | 本质 | 落地方式 | 算力门槛 |
|---|---|---|---|
| 生成/模拟（World Labs Atlas、Cosmos、DreamDojo） | 生成可交互 3D/物理一致视频 | 数字孪生、仿真训练场 | 巨量，与 Cloumi 无关 |
| **理解/规划（JEPA、DreamerV3、DIAMOND、LeWM）** | 学环境内部表征、预测后果、规划 | **latent 空间预测 + 规划** | 可小 |

Cloumi 只走右侧分支：不是「预测像素」（浪费容量在光照/纹理），而是
「观测 → latent state → 预测下一 state → 在 state 空间规划」。

## 关键外部背书：LeWM（LeCun 团队，2026）

- **15M 参数、单 GPU 几小时、仅 2 个 loss term**，从像素端到端学出物理量，
  规划比 DINO-WM 快 48×。
- 核心是 **SIGReg**（Sketched Isotropic Gaussian Regularization）：把 latent 投影到
  随机方向做 Epps–Pulley 正态性检验，强制 latent 分布匹配各向同性高斯，一个正则项
  就治好了 JEPA 的表征坍缩——**无需 stop-grad / EMA / 预训练编码器**。
- 规划：CEM 在 latent 空间滚动 predictor，选最接近 goal embedding 的动作序列。

### LeWM 官方源码调研结论（lucas-maes/le-wm）

架构（端到端，仅 2 个 loss term）：

```
pixels (B,T,C,H,W) ─► ViT-tiny(patch14,224²,no-pretrain) ─► CLS [B·T,192]
                   ─► projector MLP(192→2048→192, BatchNorm1d+GELU) ─► emb (B,T,192)
action (B,T,A)     ─► Embedder(Conv1d 1×1 + MLP·SiLU) ─► act_emb (B,T,192)

预测：ctx=emb[:,:3], act=act_emb[:,:3]
     ─► ARPredictor（Transformer depth=6, heads=16, dim_head=64, mlp_dim=2048,
         AdaLN-zero ConditionalBlock，带 pos_embedding, dropout 0.1）
     ─► pred_proj MLP ─► pred_emb（预测 t=1..3，即下一步）

loss = MSE(pred_emb, emb[:,1:]) + 0.09 · SIGReg(emb.transpose(0,1))
```

关键实现细节（`jepa.py` + `module.py`）：

1. **predictor 是 AdaLN-zero Transformer，不是 MLP**（`ARPredictor`）：`ConditionalBlock`
   每层用 `adaLN_modulation(c) = SiLU→Linear(dim→6·dim)` 从 action embedding 生成
   `(shift, scale, gate) × (attn, mlp)` 三组调制，`modulate(x) = x·(1+scale) + shift`，
   gate 初始化为 0（残差恒等起步，稳定训练）。这是 action conditioning 的**官方答案**：
   不 concat、不 add，而是把 action 当 DiT 的条件注入每一层。
2. **action encoder = `Embedder`**：`Conv1d(A→smoothed, k=1)` + 2 层 MLP(SiLU) 到 192 维，
   与 emb 同维，才能作为条件注入 Transformer。
3. **projector / pred_proj 都是 `MLP`**（192→2048→192, BatchNorm1d+GELU）：encoder 输出
   CLS 后、predictor 输出后各接一个 MLP，latent 才真正进入预测空间。
4. **SIGReg 精确参数与本地 POC 1 的差异**（直接影响 λ）：

   | 项 | LeWM 官方 | 本地 POC 1 |
   |---|---|---|
   | 频率点 knots | **17**（linspace(0,3,17)） | 64 |
   | 投影方向 num_proj | 1024 | 1024 |
   | 是否乘样本数 B | **是**（`·proj.size(-2)`） | 否 |
   | 作用对象 | 每个时间步的 batch（`emb.transpose(0,1)`，对 T 平均） | 单个 batch z |
   | λ 权重 | **0.09** | 1.0 |

   Epps–Pulley 标准统计量含样本数因子 n，LeWM 乘了 B（batch≈128），所以统计量数值大
   一两个量级，λ 才能小到 0.09。本地漏乘 n，若照抄 λ=0.09 会正则太弱。
5. **训练超参**：history_size=3、num_preds=1（4 帧序列，前 3 帧预测第 4 帧）、
   AdamW lr=5e-5 wd=1e-3、gradient_clip 1.0、bf16、batch 128、img_size 224、
   ViT-tiny（patch14，未预训练）、frameskip=5。
6. **规划 rollout**（`JEPA.rollout`，`get_cost` 是 CEM 接口）：给定初始帧与动作候选序列
   `(B,S,T)`，用 history_size=3 的滑动窗口自回归滚动 latent，最后一步 MSE 到 goal
   embedding（`criterion`）。CEM 本体在 `stable-worldmodel` 仓库，不在 le-wm 仓库。

**对照本地 POC 1 → POC 2 要补的差距**：MLP predictor → AdaLN-zero Transformer；
无 action → Embedder + 条件注入；直接 CLS → projector/pred_proj MLP；
λ 与 knots 校准（0.09 / 17 / 乘 B）；相邻帧对 → 4 帧滑动窗口序列。

## 落地：NucleusWorld（POC 1，无动作 V-JEPA 版）

```
o_t ──► NucleusLens ──► z_t（CLS 全局表征）
z_t ──► Predictor  ──► ẑ_{t+1}
loss = MSE(ẑ_{t+1}, z_{t+1}) + λ·SIGReg(z)
```

- 源码：[`nucleus/world/world.py`](../nucleus/world/world.py)（`NucleusWorld`、`Predictor`、`sigreg`）
- 训练：[`train_world.py`](../train_world.py)（相邻帧对，`--data` 视频帧目录 / `--synthetic` 冒烟）

### SIGReg 数学

1. 把 D 维 latent 投影到 K 个随机单位方向（Cramér–Wold 定理：分布由所有 1D 投影决定）。
2. 每个方向做 Epps–Pulley 单变量正态性检验：比较经验特征函数与标准正态特征函数
   `e^{-t²/2}` 的平方距离，在 `t∈[0,t_max]` 按高斯权重梯形积分。
3. 对 K 个方向取平均。

自检实测：`SIGReg(标准高斯)=0.006`，`SIGReg(常数坍缩)=0.528`（86× 区分度），
能正确惩罚坍缩分布。

## NucleusWorld POC 2 自主设计（SSM 版，非照搬 LeWM）

> 原则：**借 LeWM 的「配方」（原理层），换 Cloumi 的「部件」（实现层）**。
> LeWM 的实验结论是通用真理（JEPA+SIGReg 可端到端、AdaLN-zero 条件注入有效、4 帧
> 窗口多步预测），照单全收；但它 encoder/predictor 全是纯注意力，与 Cloumi 的 SSM
> 基因相悖。所以把注意力部件换成 NucleusLens + MambaSSM，走出自己的省算力路线。

### 保留的「配方」（LeWM 已验证的通用原理）

1. JEPA 双 loss：`MSE(ẑ_{t+1}, z_{t+1}) + λ·SIGReg(z)`，无 stop-grad/EMA/预训练。
2. SIGReg 数学正确参数：knots=17、乘样本数 B、λ≈0.09（t_max=3、num_proj=1024）。
3. AdaLN-zero 条件注入模式：`modulate(x)=x·(1+scale)+shift`，gate 零初始化起步。
4. projector / pred_proj 两个 MLP 分离「编码空间」与「预测空间」。
5. 4 帧滑动窗口（history=3 预测第 4 帧），而非相邻帧对。

### 换掉的「部件」（Cloumi 的 SSM 特色）

| LeWM 部件 | Cloumi 替换 | 理由 |
|---|---|---|
| ViT-tiny encoder（patch14, 224²） | **NucleusLens**（BiSSM，已有） | O(N) 显存，且已实现 |
| Transformer predictor（AdaLN-zero） | **SSM predictor**（MambaSSM + 条件注入） | Mamba 的 Δ/B/C 本就是「输入依赖状态转移」，天然是 dynamics 层 |

### action conditioning 的 SSM 化（两条路线，分步走）

- **方案 A（先行，平移配方）**：把 AdaLN-zero 平移为「SSM 条件块」——action embedding
  经 MLP 生成 `(shift, scale, gate)`，调制 SSM 块的输入/输出，与 LeWM 的 ConditionalBlock
  完全同构（只是把 attention+mlp 换成 SSM）。快速验证「配方在 SSM 上同样成立」。
- **方案 B（进阶，SSM 独有亮点）**：让 action 直接注入 MambaSSM 的**选择性参数 Δ/B/C**。
  Mamba 的语义是「输入决定记什么/忘什么」，而世界模型里「action 决定状态怎么演化」——
  语义上 action 就该影响 `dt`（衰减率 Δ）与 `B`（输入门控）。做法：`dt = softplus(dt_proj(x)
  + dt_proj_a(a))`，B/C 同理。这是 LeWM（纯注意力）做不出的、只有 SSM 才有的条件方式。

分步：先做 A 验证配方平移 + SIGReg 校准，跑通 gym 环境（Reacher/Push-T）后，再上 B
做差异化。

### POC 2 落点清单

1. `world.py` 新增 `SSMPredictor`（方案 A：MambaBlock 条件版）+ `ActionEmbedder` +
   `projector`/`pred_proj`；`NucleusWorld.forward` 改为 `(x_hist, a_hist, x_next)`。
2. `train_world.py` 改为 4 帧滑动窗口序列，动作从 gym 环境收集 `(o, a, o')`。
3. `sigreg` 校准：knots=17、乘样本数 B、λ 默认改 0.09（配 batch 重标定）。
4. CEM 规划（`rollout` + `get_cost`）：复用 LeWM 的 latent 滚动逻辑，CEM 本体自实现。

### POC 2 动作条件验证（合成动力学，已通过）

用自研 `PointMass2D`（带惯性 2D 质点：动作=加速度，观察只渲染位置）生成 `(o,a,o')`，
做「真实动作 vs 零动作 vs 随机动作」黄金对照。过程中定位并修复两个隐藏 bug：

1. **BatchNorm1d train/eval 不一致（根因）**：projector/pred_proj 的 BatchNorm 是跨样本
   归一化，训练用 batch 统计量、评估用 running stats，且 `encode_seq`（B·T 样本）与
   `encode(x_next)`（B 样本）口径不一，合成数据分布又不稳 → eval 时 encode 位置敏感度
   被压掉 **53 倍**（相邻帧 latent MSE 0.3609→0.0068）。**修复：MLP 改 LayerNorm**
   （逐样本归一化、train/eval 完全一致），防坍缩交还给已校准的 SIGReg。
2. **early stopping 选坍缩点**：仅看 `val_pred` 会在 latent 坍缩初期（std→0 时 MSE
   自然低）误选坍缩 epoch。**修复：val 指标改为 `val_pred + λ·val_reg`**（完整 loss）。

修复后合成动力学黄金对照（300 条轨迹）：

| 预测条件 | pred MSE | 比值 |
|---|---|---|
| 真实动作 | **0.200** | — |
| 零动作 | 0.395 | 真实/零 = 0.51 |
| 随机动作 | 0.414 | 真实/随机 = 0.48 |
| 位置不变（基线） | 0.581 | 真实/基线 = 0.34 |

真实动作误差约为错误动作的一半，动作条件因果被真正学到（此前方案 A/B 均失败）。

**方案 C（加性外推 + Δ/B/C 注入）两路径都在起作用**（`_diag_shift.py`）：
无加性外推（仅 Δ/B/C 注入）0.324，加外推后 0.199；两条 SSM 特有的条件注入路线
叠加有效，验证了「SSM 的 Δ/B/C 是天然 dynamics 条件注入点」这一自研判断。

### CEM 规划（rollout + get_cost，自实现）

`nucleus/world/planner.py` 实现 CEMPlanner + `NucleusWorld.rollout`（`world.py`）：

- **rollout**：给定 context（T 帧观测 + T-1 步历史动作）+ 待规划动作序列 `[B,S,A]`，
  用 history=3 滑动窗口自回归滚动 latent（每步取「最后 T 帧 latent + 最后 T 步动作」
  喂 `predict`，取最后位置追加），返回 S 步后的最终 latent。对齐 LeWM 的滚动语义。
- **get_cost**：最终 latent 到 goal latent 的平方距离（`criterion`）。
- **CEM 本体自实现**（不依赖 stable-worldmodel）：维护动作高斯分布 `(mean,std)`，
  每轮采样 population → rollout 算 cost → 取 elite 重估分布，迭代 iters 轮返回 mean。

合成动力学端到端验证（`_eval_cem.py`，30 个场景，horizon=5，目标距离 8px）：
CEM 规划平均到达误差 **12.4px** vs 随机动作 16.7px（改善 25%），证明「latent 动力学 +
CEM」能导航。精度受限源于世界模型预测误差（真实动作 MSE≈0.2 非完美）经 5 步自回归
累积，属预期，后续可增大 horizon/迭代或换更强 predictor 提升。

## POC 3：WorldFlow 生成头（动作条件 flow matching 想象下一帧）

> DIAMOND 路线，但换 Cloumi 部件：tokenizer 用 **NucleusPhoton**（连续 token，去 VAE/
> VQ），生成用 **flow matching**（直线路径 + 速度场 + Euler 积分），条件注入用「历史帧
> token 拼接 + 动作 adaLN」，契合 SSM 序列建模（无需 cross-attention）。

### 组件与训练

- 源码：[`nucleus/world/world_flow.py`](../nucleus/world/world_flow.py)（`WorldFlowMatcher`、
  `sample_next_frame`）、[`train_world_flow.py`](../train_world_flow.py)（两阶段）。
- `WorldFlowMatcher`：复用 `TimeEmbed`/`AdaLNBiSSMBlock`（与 WaveFlow 同源），把历史帧
  latent `ctx` 拼到噪声化下一帧 `z_t` 前，BiSSM 序列建模后只取 `z_t` 部分；动作经
  `action_proj` 与时间嵌入相加作 adaLN 调制。输出零初始化（初始速度=0，训练稳）。
- 训练：阶段 1 训 Photon 重建（合成高斯斑块帧）；阶段 2 冻结 Photon，`z0~N(0,1)`、
  `t~U[0,1]`、`z_t=(1-t)z0+t·z1`，MSE(v, z1-z0)。
- **关键修复**：初版用单帧 ctx，但 `PointMass2D` 带随机初速（惯性），单帧无法推断速度
  → 任务欠定。改为 `--ctx-len 3` 多帧历史堆叠，速度从帧间位移可推断，任务才可解。

### 验证结果（合成动力学，速度场方向已学到）

在 t=0.5（z_t 含 50% z1 信息）处，flow 预测速度场与真实 `v=z1-z0` 的**余弦相似度
cos≈0.88**、幅度比≈0.87（`_diag_world_flow.py`）——证明「历史帧 + 动作 → 下一帧 latent」
的生成映射被真正学到，动作条件注入有效。

### 根因诊断：连续无正则化 latent 让端到端采样失败

端到端采样（t=0 纯噪声起点）结果接近随机（生成重心误差 ≈16px，vs 惯性外推 5.5px），
且**加强训练（flow_depth 6、更多数据）与降维（dim 64→16）均不改善**。三项诊断定位根因：

1. **latent 线性还原位置 R²=0.9992**（`_diag_latent_structure.py`）：位置信息在线性意义
   上完整存在，但主成分谱显示前 20 维才解释 95% 方差——位置被**非线性、信息分散**地
   编码到大量维度。
2. **速度场方向随 t 平滑退化**：cos 从 t=0.5 的 0.88 掉到 t=0 的 0.60——flow 只在「z_t
   含 z1 信息」时能校正，在「纯噪声起点」无法从 ctx+a 推断 z1。
3. **可预测性上界 R²=0.16**（`_diag_predictability.py`）：8 维特征（3 帧重心+动作）能
   线性还原真实下一帧**位置** R²=0.86，但只能还原下一帧 **latent z1** R²=0.16——z1 的
   绝大部分自由度与位置/动作无关（自编码器只约束 decode、不约束 latent），对 flow
   而言是不可约噪声。

**结论**：这是 DIAMOND 用 **VQ-VAE（离散 latent）而非连续 latent 的根本原因**——离散化
把「预测任意实数向量」变成「预测 code 类别」（可预测、低熵），消除冗余自由度。POC 3
验证了「flow matching 生成头 + 动作条件」路线本身可行（速度场方向 cos 0.88），同时
严谨暴露了「连续无正则化 latent」的关键缺陷。

### 下一步（三选一，按代价递增）

1. **VQ 离散化 latent**（DIAMOND 正统）：给 Photon 加 codebook 量化，flow 改预测 code。
2. **PCA 降到位置子空间**（最小改）：只保留 latent 前 2~8 个主成分做 flow matching。
3. **确定性预测器引导**：用 POC 2 的 `NucleusWorld` 预测 z1 均值，flow 只做残差生成。

## 落地路径

- **POC 1（已实现）**：无动作 V-JEPA 版，验证「Helix 视觉编码器 + latent 预测 +
  SIGReg」能稳定学出不坍缩的世界表征。用真实视频帧数据训练后，判据：① latent std
  不归零（趋近 1）；② 预测误差下降；③ surprise 检测——对「物理不可能」帧序给高误差。
- **POC 2（已实现）**：SSM predictor（AdaLN-zero 条件注入）+ ActionEmbedder +
  projector/pred_proj，SIGReg 校准，4 帧窗口，合成动力学黄金对照通过 + CEM 规划。
- **POC 3（已实现，见上）**：WorldFlowMatcher 动作条件 flow matching 生成头；速度场
  方向学到（cos 0.88），端到端采样受限于连续 latent 冗余，下一步走 VQ/PCA 降维。

## 与 Cloumi 其他模块的呼应

- **Prism 的「模态坍塌」= JEPA 的「表征坍缩」，同一病**：纯 next-token / 预测 loss
  太弱，语言先验或常数解就够压低 loss。SIGReg ≈ 之前给 Prism 加的「对比损失」方向，
  LeWM 独立印证了「防坍缩正则」是对的。
- **Wave（生视频）是微型世界模型雏形**：时空连续 token 重建 = 无动作的下一步预测。
- **HelixSSM 是天然 dynamics 层**：选择性 SSM 的 `decay=exp(dt·A)` 维护递推状态预测
  未来，正是世界模型「用紧凑状态预测下一步」的核心；POC 1 的 MLP predictor 后续可换
  成 SSM。

## 务实判断

世界模型对当下「对话 + 看图说话」仍是远期方向；但 POC 1 几乎零新组件（复用
NucleusLens + SIGReg），值得做——它只验证一个关键假设：「HelixSSM 底座 + SIGReg 能
稳定学出 latent 世界表征」。若成立，Cloumi 就多一条「省算力世界模型」路线，且天然
复用到具身/规划。
