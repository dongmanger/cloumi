# NucleusWave（波）—— 时序连续 token 生视频

> Nucleus 的「波动性」半边：视频 → 时空 PatchEncoder3D → SSM 序列建模 → PatchDecoder3D 还原。
> 对应「光」的角色：合光·波动性（生视频 / 运动序列）。源码见 [`nucleus/video/wave.py`](../nucleus/video/wave.py)。

与 [NucleusPhoton](photon.md)（粒子性，生图）共同呼应光的**波粒二象性**，与 Nucleus（原子核）
同属物理域。

## 设计依据（M4V / Long-Context SSM Video World Model）

- 视频是 3D 数据 `[B, T, C, H, W]`，先做「时空 patch 化」（时间 + 空间一起切）；
- 用 SSM 建模时空 token 序列——Mamba 块比 attention 减少约 45% FLOPs，且 SSM 状态 O(1)
  对长时序（多帧）天然友好。

## 结构

```
NucleusWave（生视频）:  PatchEncoder3D → BiSSM×N → PatchDecoder3D   # 时空连续 token 重建闭环 MSE
                        视频 [B,C,T,H,W] → 时空 token [B,N,dim] → 双向 SSM 时空序列建模 → 重建视频
```

当前为「重建闭环」：`MSE(video, decode(encode(video)))` 可训练，验证时空连续 token 表达
视频信息——等价于「时空连续 tokenizer」。真正 text-to-video 的**自回归生成头 + flow matching**
尚未接入。

## 关键实现

| 类 | 职责 |
|---|---|
| `PatchEncoder3D` | 视频 → 时空 patch 连续 token：一次 `Conv3d` 完成时空 patch 化 + 投影 |
| `PatchDecoder3D` | 时空 token → 视频：`ConvTranspose3d` 还原（与 Encoder 互逆），末尾 `sigmoid` 约束输出到 [0,1] |
| `NucleusWave` | `PatchEncoder3D → (+pos_embed) → BiSSMBlock×depth → PatchDecoder3D`，时空 MSE 重建 |

`NucleusWave` 内置可学 `pos_embed`（`[1, n_tokens, dim]`），因为 BiSSM 顺序敏感，
而时空 token 的 flatten 顺序会打散 3D 邻接。

## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `num_frames` | 8 | 视频帧数，须能被 `t_patch` 整除 |
| `img_size` | 32 | 单帧边长，须能被 `patch_size` 整除 |
| `t_patch` | 2 | 时间维 patch（帧分组） |
| `patch_size` | 8 | 空间维 patch |
| `in_channels` | 3 | 输入通道 |
| `dim` | 128 | 时空 token 维度 |
| `depth` | 6 | BiSSMBlock 层数 |
| `d_state` | 16 | SSM 状态维度 |

## 自检结果

`python -m nucleus.wave`（自检用 `num_frames=8, img_size=32, t_patch=2, patch_size=8, dim=64, depth=4`）：

| 项 | 结果 |
|---|---|
| 输入 → 输出 | `(2, 3, 8, 32, 32) → (2, 3, 8, 32, 32)` ✓ |
| 重建 MSE | 1.35（随机初始化，未训练；sigmoid 输出已约束到 [0,1]） |
| 梯度回传 | `encoder.conv.weight.grad` 非零 ✓ |

## 调试记录（2026-09-27）

真实小训练（移动亮斑合成视频）验证重建可收敛：MSE 23.5 → 0.03。与 Photon 共同修复：

1. **SSM 衰减记忆仅 ~1 步（全局，与 Prism 同源）**：`MambaSSM.A_log` 原初始化为 0 →
   `A=-1` 全最短记忆，已改 S4D-real 初始化 `A_log = log(1..d_state)`。
2. **无位置编码**：加可学 `pos_embed`。
3. **decoder 无输出约束**：加 `sigmoid`，约定输入归一化到 `[0,1]`。

未改的隐患：**时间维双向 SSM 破坏因果性** —— 当前重建闭环双向更好，但未来接自回归生成头时，
时间维不能「偷看未来」，需改为单向（因果）扫描。

## 下一步

接上**自回归生成头 + flow matching（去噪）**，完成 text-to-video；与 [NucleusPhoton](photon.md)
共享同一套连续 token 底座。
