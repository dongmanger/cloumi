# NucleusLens（透镜）—— 双向 SSM 视觉编码器

> 多模态架构的「眼睛」：把图像变成视觉 token 序列，供 Projector 桥接进 HelixLM。
> 对应「光」的角色：眼睛（感知）。源码见 [`nucleus/multimodal/lens.py`](../nucleus/multimodal/lens.py)。

## 设计依据

图像是 2D 数据，而 `MambaSSM` 是 1D 序列模型，直接 flatten 会丢失 2D 结构。采用
**双向扫描**（Vim / Vision Mamba 思路）补偿：

- 反向扫描 = 序列 `flip` 后再 scan 再 `flip`；
- 前向 / 反向共享同一套参数（SSM 位置无关）；
- 复用 `MambaSSM` 的输入依赖 Δ/B/C 与并行关联扫描（`associative_scan`）。

相比标准 ViT 的收益：注意力矩阵 O(N²) 的显存与 FLOPs → SSM O(N)，同参数量下
长序列 / 高分辨率更省显存。

## 结构

```
图像 [B, C, H, W]
  → PatchEmbed（一次 Conv2d 完成 patch 化 + 投影）
  → [CLS] + 位置编码
  → BiSSMBlock × N
  → LayerNorm
  → 视觉 token [B, 1+N, embed]    # [CLS] 全局表征 + N 个 patch token
```

## 关键实现

| 类 | 职责 |
|---|---|
| `BiSSM` | 双向选择性状态空间：`ssm(x) + ssm(x.flip).flip`，两次扫描结果相加 |
| `BiSSMBlock` | 基本块：`LayerNorm → 双向 SSM → 残差`（去掉 MLP 保持轻量，ViT 式） |
| `NucleusLens` | 编码器主体：patch 化 + [CLS] + 位置编码 + N 层 BiSSMBlock + LayerNorm |

## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `img_size` | 224 | 输入图像边长（正方形） |
| `patch_size` | 16 | patch 边长，须整除 `img_size` |
| `in_channels` | 3 | 输入通道 |
| `embed` | 192 | 视觉 token 维度 |
| `depth` | 12 | BiSSMBlock 层数 |
| `d_state` | 16 | SSM 状态维度 |

## 自检结果

`python -m nucleus.lens`（自检用 `img_size=224, patch_size=16, embed=96, depth=6`）：

| 项 | 结果 |
|---|---|
| 输入 → 输出 | `(2, 3, 224, 224) → (2, 197, 96)` |
| 参数量 | 233,568 |
| 梯度回传 | `cls_token.grad` 非零 ✓ |

## 下一步

作为 NucleusPrism 的编码器，需配合 Projector + 两阶段训练（对齐 / 多模态 SFT）
才能真正用于图文理解；见 [prism.md](prism.md)。
