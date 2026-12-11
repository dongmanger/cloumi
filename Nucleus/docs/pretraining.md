# 预训练（Pretraining）及其重要性

> Cloumi / Nucleus 训练范式第一步：在大规模纯文本语料上做 next-token 预测，
> 让模型先学会「语言底层规律」与「SSM 长记忆」，再进入下游 SFT。这是小模型
> 能否逼近自身容量上限的关键，**SFT 无法替代**。

## 预训练 vs SFT

| 维度 | 预训练 | SFT |
|---|---|---|
| 数据 | 大规模纯文本（无需标注） | `(input, output)` 标注对 |
| 目标 | 无监督 next-token 预测 | 监督学习指令 / 对话格式 |
| 学到什么 | 语言统计规律 + SSM 长记忆 | 任务格式与回答模式 |
| 类比 | 打地基 | 装修 |

## 为什么预训练对小模型至关重要

1. **语言底层规律只能在大规模 next-token 语料上学到。** SFT 数据规模小、模式单一，
   只够让模型「背格式」，学不到词汇 / 语法 / 常识等底层统计。
2. **SSM 的衰减记忆需要专门训练才能变长。** `A_log` 初始化为 0 时有效记忆仅 ~2 步，
   长文本与知识问答在结构上就「够不着」；只有大规模预训练才能把记忆通道训练出来。
3. **scratch SFT 的实证教训**：6.5M teacher 无预训练、从零 SFT（30~60 epoch），结果
   只具备「短寒暄 + 算术兜底」，知识问答不可靠。加预训练后模型才逼近自身容量上限，
   而非只背 SFT 模式。

## 本项目预训练实践

数据源：`pretrain_zh.*.jsonl` 分片（由 `_prep_pretrain_data.sh` 产出，`input` 为空 →
全文 next-token 训练，总规模约 8 亿字符）。

### e3 阶段（字符级词表）
- 词表：`vocab_zh_cn.json`（3849 字符级纯中文）
- 30M 架构：`embed 512 / layers 12 / d_state 64 / n_scales 2 / window 16 / n_heads 4 / expand 1`
- 前 6 分片 × 3 epoch（Chinchilla 最优附近，重点解决旧 1-epoch 欠拟合）
- `max-seq 256 / batch 32 / lr 5e-5`
- 脚本：[`_run_pretrain_30m_e3.sh`](../../_run_pretrain_30m_e3.sh)

### B 阶段（BPE 8k + 显式记忆槽）
- 词表：`vocab_bpe_8k.json`（经 `_resize_bpe.sh` 从 e3 主干切换到 BPE 8k 子词）
- 开启 `--mem-slots`（静态 64 + 动态 64），`max-seq 512 / batch 16`
- 目的：让 BPE 子词 embedding 与新增 memory 参数一起学起来，为下游代码任务铺路
- 脚本：[`_run_pretrain_bpe_mem.sh`](../../_run_pretrain_bpe_mem.sh)

### 6.5M 补预训练
- 复用 6.5M teacher 架构：`embed 256 / layers 8 / d_state 32 / n_scales 2 / window 16 / n_heads 4 / expand 1 / qkv-rank 128 / no-rope`
- 前 2 分片 × 3 epoch，`max-seq 256 / batch 16 / lr 5e-5`
- 预训练后接 SFT（`_run_sft_65m.sh`，`max-seq 512` 覆盖 p99=482 字符）
- 脚本：[`_run_pretrain_65m.sh`](../../_run_pretrain_65m.sh)

## 关键结论

- **loss 单调下降 ≠ 能力到位**：SFT 上交叉熵能压下来，但模型可能只学会通用先验 / 格式，
  没有真正学到底层规律（与多模态「模态坍塌」同源教训）。
- **预训练是「学语言」的必要步骤，SFT 不能替代**；正确顺序必须是 预训练 → SFT。
- **预训练语料宁多勿少**，多 epoch 优于单 epoch（旧 1-epoch 方案欠拟合）。
