# NucleusPrism（棱镜）—— 多模态视觉-语言理解

> 「眼睛 + 桥 + 脑」：NucleusLens（视觉编码器）→ Projector（跨模态桥）→ HelixLM（语言主干）。
> 对应「光」的角色：分光（理解）。源码见 [`nucleus/multimodal/prism.py`](../nucleus/multimodal/prism.py)。

## 设计依据

复用 HelixLM 主干，不另起炉灶（LLaVA / Xmodel-VLM 式）：

- NucleusLens 把图像变成视觉 token `[B, 1+N, embed_lens]`（见 [lens.md](lens.md)）；
- Projector 把视觉 token 对齐到 HelixLM 的 embedding 维度（2 层 MLP）；
- HelixLM 复用其 `layers / ln_final / out_head`，只绕过 `tok_emb`（视觉 token 已由
  projector 得到 embedding，文本 token 单独走 `tok_emb`）。

## 结构

```
NucleusPrism（理解）:  NucleusLens → Projector → HelixLM
                       视觉 token [B,1+N,·] →（可选池化到 1+g²）→ 对齐到 llm_dim → 与文本 token 拼接
                       → 过 HelixLM 主干 → logits [B, P+T, vocab]   # 视觉 token 作条件前缀，只对文本段算 next-token 损失
```

## 关键实现

| 类 | 职责 |
|---|---|
| `Projector` | 跨模态桥：`LayerNorm → Linear → GELU → Linear`（LLaVA 式 2 层 MLP） |
| `NucleusPrism` | 组合 `lens + llm + projector`；`forward(img, text_tokens)` 输出 `logits` |
| `NucleusPrism._vision` | 图像 → 已对齐到 `llm_dim` 的视觉 token；`pool_grid > 0` 时把 `N` 个 patch 自适应平均池化成 `g×g` 并保留 CLS（视觉 token 数 `1 + g²`） |
| `_run_llm` | 复用 HelixLM 的 `layers`（含 `shared_layers` 跨层共享）/`ln_final`/`out_head`，绕过 `tok_emb` |

`Projector` 输出维度由 `llm.tok_emb.weight.shape[1]` 自动取 HelixLM 的 embed 维度，
无需手动对齐。

## 两阶段训练

训练入口 [`train_prism.py`](../train_prism.py)，LLaVA / Xmodel-VLM 式：

1. **阶段 1 对齐**：冻结 NucleusLens + HelixLM，只训 Projector（**词表扩展过的底座还要放行
   `tok_emb`/`out_head`**，否则新增的词表行是随机初始化且永远学不到，loss 会卡死），用 image-caption 数据；
2. **阶段 2 微调**：解冻 HelixLM（`--unfreeze-lens` 可同时解冻视觉编码器），做多模态指令 SFT。

```bash
python Nucleus/train_prism.py --data dataset/vlm_pairs.jsonl --stage 1 --save ckpt/prism_stage1.pt
python Nucleus/train_prism.py --data dataset/vlm_pairs.jsonl --stage 2 --init ckpt/prism_stage1.pt --save ckpt/prism_stage2.pt
```

视觉 token 数与窗口长度必须匹配：helix 的局部窗口是唯一的精确召回通路，视觉前缀超过
`window` + SSM 有效记忆长度时文本就看不到图。用 `--pool-grid 4`（视觉 token 压到 17）配
`--window 256` 可全覆盖；详见下文「训练实录与模态坍塌」。

数据格式（jsonl，与 `dataset/download_vlm_data.py` 输出一致）：
`{"image": path, "prompt": "<image>\n描述", "response": caption}`；训练只对 response 段算 next-token 损失。

## 自检结果

`python -m nucleus.prism`（自检用 `lens(img_size=64, patch_size=16, embed=32, depth=2)`
+ `HelixLM(vocab_size=100, embed=64, num_layers=2)`）：

| 项 | 结果 |
|---|---|
| logits 形状 | `(1, 1 + 16 + 8, 100)` = `(1, 25, 100)` ✓ |
| 链路 | NucleusLens → Projector → HelixLM 正常 ✓ |

## 训练实录与模态坍塌（2026-09-27）

用远程算力平台（RTX 2080 Ti 11GB）训练了一轮完整的多模态对齐，结果是**失败的典型案例**，
记录在此以免重蹈覆辙。

### 配置与结果

- 底座：`nucleus_helix_teacher_v4_exp.pt`（embed=256, layers=8, d_state=32, n_scales=2,
  window=16, n_heads=4, expand=1, vocab=4623；`tok_emb` 与 `out_head` 不绑定）。
- 数据：30000 条纯中文图文对（CJK≥55% + 64×64 像素近似去重 + caption 20–180 字），
  有效 29484（train 26536 / val 2948）。
- 阶段1（3ep, lr 1e-3, 冻结 LLM 主干但放行 `tok_emb`/`out_head`，embedding 用 0.3×lr）：
  val 3.1942 → 3.0905 → **3.0744**
- 阶段2（5ep, lr 2e-4, 全参数）：val 2.7681 → 2.6588 → 2.5903 → 2.5598 → **2.5558**
- batch 6 / max_seq 192，显存 6.7GB / 11GB，两阶段 val 全程单调下降、无过拟合。

**loss 曲线很漂亮，但模型没在看图。**

### 现象

实测看图说话：中文通顺、`<unk>` 已彻底消失（词表修复生效），但**描述与图片内容不符**，
且与**纯黑图**输出几乎一致 —— 干菌图被描述成「圆形的金属或织物」，白色抽屉柜被描述成
「白色背景中间有个文本框」，太极图被描述成「一个人穿黑色长袖衬衫」。模型只是在靠语言先验
编模板（"这张图片展示了…"），阶段1 val 只降 0.12 就是对齐失败的信号。

### 诊断（三步，脚本在仓库根目录）

| 脚本 | 测什么 | 结果 |
|---|---|---|
| `_diag_prism.py` | 视觉是否影响输出 | Projector 输出 std=**4.474**/absmax=21.8 vs 文本 embedding std=**0.059**/absmax=0.47（差 ~76×）；4 张不同真实图 + 1 张纯黑图，next-token 分布两两 L1 仅 **0.0149~0.0555**，top1 恒为「这」≈0.88；视觉前缀整体置零，分布 L1 只变 **0.0372** |
| `_diag_ctx.py` | 记忆长度与位置敏感度 | `A_log=[-0.113,-0.078] → A≈-0.89/-0.93`（几乎没偏离初始化），`dt` 均值 0.737 → 每步衰减 **0.51** → **SSM 有效记忆 ≈ 1.5 步**；最后一个文本位置对各输入的梯度范数：视觉段 8.9e-4 vs 文本段 1.87 → **比值 0.0005（差 2000 倍）** |
| `_diag_window.py` | 只加大窗口能否救回 | 同一 checkpoint 改窗口重建（window 不是参数，零成本）：window=16/64/128/384 → 视觉/文本梯度比 0.00048/0.00085/0.00079/0.00087，图间 L1 max 0.0555/0.1065/0.0997/0.0941 → **单靠加大窗口救不回来** |

### 根因

`window=16` 的局部窗口是**唯一可靠的精确召回通路**（多尺度 SSM 是衰减记忆，`decay = exp(dt·A)`，
`A_log` 不专门训练就停在 -1 附近，有效记忆仅 ~1.5 步）。而视觉前缀有 **197 个 token 且排在
文本之前**，等生成答案时早已滑出 16 窗口、SSM 里也衰减归零 ——
**答案位置在结构上就够不着视觉**，模态坍塌是必然，不是调参能解决的。

Projector 输出比文本 embedding 大 76 倍确实存在，但 `HelixBlock` 是 pre-LN（`x = self.ln(x)`），
输入端量级差异会被吸收，**不是主因**。

### 教训

1. **loss 单调下降 ≠ 多模态对齐成功**：语言先验（prompt → 通用 caption 模板）就足以把
   交叉熵压到 2.5，不需要任何视觉信息。
2. **投长训练前必须先做「视觉可辨识性」单元测试**：换图看 next-token 分布差异（L1 > 0.3 才算
   真在用图）+ 各位置梯度范数比。这次省下了几小时的无效重训。
3. 视觉 token 数与 LLM 的召回通路长度必须匹配：前缀长度超过窗口 + SSM 记忆长度时，
   视觉必然被丢弃。

### 已实施但**尚未验证**的修复

1. `pool_grid`：把 196 个 patch 自适应平均池化成 `4×4` + CLS → **视觉 token 197 → 17**；
2. `window` 16 → **256**（≥ 视觉 17 + 文本 192 = 209，等于全覆盖），让文本能直接精确注意到
   全部视觉 token，不再依赖只有 ~1.5 步记忆的 SSM；
3. `train_prism.py` 新增 `--pool-grid`，并**从超参继承列表里移除 `window`**（否则会被底座
   ckpt 的 16 覆盖）；ckpt 元数据新增保存 `pool_grid`。

顺序仍保持「视觉在前」，因此训练的 loss 切片逻辑（`logits[:, vis_len:]`）不用改。
本地形状自检通过：`vis_len=17`、logits `[2, 37, 4623]`、梯度可回传。

探针脚本 `_probe_s1.sh`（只跑阶段1 一个 epoch，约 23 分钟）**已就位但未执行**，
验证判据是**图间 L1 > 0.3** 且视觉/文本梯度比显著上升（≫0.001）；达标才投全量。

若探针仍不达标，下一步依次尝试：给 `Projector` 输出加 LayerNorm 把视觉 token 尺度对齐到
文本 embedding；在 loss 里加 image-text 对比损失强制视觉可辨识；增加阶段1 轮数或单独放大
lens 学习率。

## 下一步

- 接入真实图文数据：用 WSL 运行 `dataset/download_vlm_data.py` 生成 `vlm_pairs.jsonl`，或自行准备同格式 jsonl；
- 词表默认 `ByteVocab`（260，零构建覆盖中文），也可 `--vocab-file` 复用训练好的中文词表。
