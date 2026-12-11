# NucleusPhoton（光子）—— 自回归连续 token 生图

> Nucleus 的「合光」半边（粒子性）：图像 → PatchEncoder → 序列建模 → PatchDecoder 还原图像。
> 对应「光」的角色：合光·粒子性（生图 / 静态帧）。源码见 [`nucleus/image/photon.py`](../nucleus/image/photon.py)。

## 设计依据（去 VAE / 去 VQ，回自回归）

- **FlowTok / V²Flow**：图像可压成「连续 token 序列」直接做序列建模，无需 VQ 离散化，
  也无需 VAE 重建 decoder 之外的潜空间约束；
- **NextStep-1**：自回归主干 + 连续 token 是可行的省算力生图路线。

这与 HelixLM 自回归天生同源——不需要外挂潜空间扩散。

## 结构

```
NucleusPhoton（生图）:  PatchEncoder → BiSSM×N → PatchDecoder    # 连续 token 重建闭环 MSE
                        图像 [B,C,H,W] → 连续 token [B,N,dim] → 双向 SSM 序列建模 → 重建图像
```

当前为「重建闭环」：`MSE(image, decode(encode(image)))` 可训练，验证连续 token 表达图像
信息——等价于「连续 tokenizer」。真正 text-to-image 的**自回归生成头 + flow matching（去噪）**
尚未接入。

## 关键实现

| 类 | 职责 |
|---|---|
| `PatchEncoder` | 图像 → patch 连续 token：一次 `Conv2d` 完成 patch 化 + 投影（不量化） |
| `PatchDecoder` | 连续 token → 图像：`ConvTranspose2d` 还原 patch（与 Encoder 互逆），末尾 `sigmoid` 约束输出到 [0,1] |
| `NucleusPhoton` | `PatchEncoder → (+pos_embed) → BiSSMBlock×depth → PatchDecoder`，MSE 重建 |

`NucleusPhoton` 内置可学 `pos_embed`（`[1, n_patches, dim]`），因为 BiSSM 是顺序敏感的，
而 2D 图 row-major flatten 会打散空间邻接，需显式注入 patch 位置。

## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `img_size` | 64 | 输入图像边长（正方形） |
| `patch_size` | 8 | patch 边长，须整除 `img_size` |
| `in_channels` | 3 | 输入通道 |
| `dim` | 128 | 连续 token 维度 |
| `depth` | 8 | BiSSMBlock 层数 |
| `d_state` | 16 | SSM 状态维度 |

## 自检结果

`python -m nucleus.photon`（自检用 `img_size=64, patch_size=8, dim=128, depth=4`）：

| 项 | 结果 |
|---|---|
| 输入 → 输出 | `(2, 3, 64, 64) → (2, 3, 64, 64)` ✓ |
| 参数量 | 215,171（含 pos_embed） |
| 重建 MSE | 1.41（随机初始化，未训练；sigmoid 输出已约束到 [0,1]） |
| 梯度回传 | `encoder.conv.weight.grad` 非零 ✓ |

## 调试记录（2026-09-27）

真实小训练（有结构合成图，非噪声）验证重建可收敛：MSE 49.9 → 0.03。排查并修复了三个问题：

1. **SSM 衰减记忆仅 ~1 步（全局，与 Prism 同源）**：`MambaSSM.A_log` 原初始化为 0 →
   `A=-1` 全最短记忆。已改为 S4D-real 初始化 `A_log = log(1..d_state)`，不同状态通道记忆
   从 1 步到 `d_state` 步不等。详见 [mamba.py](../nucleus/text/mamba.py)。
2. **无位置编码**：加可学 `pos_embed`。
3. **decoder 无输出约束**：加 `sigmoid`，约定输入归一化到 `[0,1]`。

未改的隐患：`PatchDecoder` 用 `int(N**0.5)` 假设方形网格（当前 `n_patches` 恒为平方数，安全）。

## 下一步

接上**自回归生成头 + flow matching（去噪）**，才能完成真正的 text-to-image；
之后与 [NucleusWave](wave.md) 共享同一套连续 token 底座，形成生图 / 生视频统一路线。
