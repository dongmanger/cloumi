# CloumiInfer

Cloumi Helix 模型的独立推理框架（暂定名）。类比 DeepSeek 的 DeepInfer：把 Nucleus 里的推理链路抽出来，
自成一套仓库，**不 import nucleus**。

- Python 推理内核 + 统一采样器（`sampling.py` 是全框架唯一的 token 选择实现）
- 三种解码：`standard`、`silent-dash`（Engram 草稿投机，主模型整段验证）、
  `early-rise`（早退层高置信提前出词）
- Kernifer 协议层：控制标记词表、轨迹解析与状态机回放、约束解码白名单
- OpenAI 兼容服务（`/v1/chat/completions` + SSE）+ Web 调试台
- 权重：`.pt`（兼容现状）与自描述目录（`config.json + tokenizer.json + 权重`）互转
- C 后端：INT8/INT4 量化导出、内核版本与 sha256 校验、安全的部署流程
- CLI：交互对话、单条/批量生成、性能基准

## 安装

```bash
pip install -e .              # 最小依赖（torch）
pip install -e .[server]      # OpenAI 服务 + 调试台（fastapi/uvicorn）
pip install -e .[convert]     # 自描述目录转换 / C 导出（numpy/safetensors）
pip install -e .[dev]         # 测试（pytest/httpx）
```

要求 Python >= 3.8，torch >= 2.1；Windows/Linux CPU 均可跑。

## CLI

```bash
cloumi-infer chat   --ckpt checkpoints/text_model.pt
cloumi-infer generate --ckpt checkpoints/text_model.pt --prompt "你好" --stream --stats
cloumi-infer generate --ckpt checkpoints/text_model.pt --input prompts.jsonl --output out.jsonl
cloumi-infer bench  --ckpt checkpoints/text_model.pt --max-tokens 64 --repeats 3
```

采样参数（`chat` / `generate` / `serve` 共用）：`--max-tokens --temperature --top-k --min-p
--rep-penalty --min-gen --force-prefix --seed --no-ban-punct`。
`--temperature 0` 为贪心；`--seed` 可复现随机采样。

解码附属物：

```bash
# 投机解码：草稿可以是独立权重，也可以随机初始化（仅验证通路）
cloumi-infer generate --ckpt run/model.pt --decode-mode silent-dash \
    --draft checkpoints/engram_draft.pt --gamma 4 --prompt "你好"

# 早退解码：需要 ckpt 带 early_exit_layers
cloumi-infer generate --ckpt run/model.pt --decode-mode early-rise \
    --early-threshold 0.9 --prompt "你好"
```

`--draft` 加载独立草稿权重（Nucleus 训练时临时构建，**不随主 ckpt 保存**）；
`--draft-slots N` 随机初始化草稿表，只用于打通链路，不保证加速。

Kernifer 协议（需要训练过控制标记的 ckpt）：

```bash
cloumi-infer generate --ckpt Kernifer/ckpt/kernifer_human_v3.pt \
    --vocab checkpoints/pro/45m/Cloumi-V1-Electron-45M-Pro.pt.vocab.json \
    --kernifer --temperature 0 --max-tokens 160 \
    --prompt "<|thread p role=prover|>
<question id=1 parent=0> 所有麻雀都是鸟，咪咪是麻雀。咪咪是鸟吗？请逐步推理。
"
```

输出末尾会附 `[kernifer] {"nodes":6,"errors":0,"answer":""}`：轨迹被解析成
状态机后的节点数、无法回放的动作数、答案槽当前值。

批量输入支持 `.jsonl`（每行 `{"prompt": "..."}`）与纯文本（每行一条），输出每行一条
JSON 记录（prompt / text / 用量 / TTFT / tok/s；`--kernifer` 时附 `kernifer` 摘要）。

## Python API

```python
from cloumi_infer import load_model, InferenceEngine, SamplingConfig

loaded = load_model("checkpoints/text_model.pt", device="cpu")
eng = InferenceEngine(loaded.model, loaded.vocab, "cpu", loaded.vocab_size)

print(eng.generate("你好", SamplingConfig(temperature=0.6)).text)

for piece in eng.generate("你好", SamplingConfig(max_tokens=64), stream=True):
    if isinstance(piece, dict):
        print("\n", piece["__result__"].tokens_per_s, "tok/s")
    else:
        print(piece, end="", flush=True)
```

`GenerationResult`：`text / prompt_tokens / completion_tokens / ttft_ms / total_ms /
tokens_per_s / steps / decode_mode / decode_stats`。

Kernifer 协议层：

```python
from cloumi_infer.reasoning import KerniferRunner, KerniferVocab, replay

# 1) 离线回放已有轨迹（不调模型）
rr = replay("<|thread p role=prover|>\n<question id=1 parent=0> 1+1=?\n"
            "<step id=2 parent=1> 1+1=2\n<|ans v=1|> 2")
print(rr.answer.value, len(rr.kernifer.nodes), rr.errors)

# 2) 用引擎生成轨迹并回放（需带协议标记的 ckpt）
runner = KerniferRunner(eng)
result, rr = runner.generate_and_run(prompt, SamplingConfig(temperature=0))

# 3) 约束解码：只允许控制标记与指定 id
cfg = runner.constrained_cfg(SamplingConfig(temperature=0), extra_ids=[...])
```

`replay` 对真实模型输出容错（`</step` 开标签、`back node=` 别名、引用不存在的
节点等），失败动作进 `rr.errors`，不会中断整条轨迹。

## 权重格式

两种都可直接 `--ckpt` 指向：

1. **`.pt`**：Nucleus 训练产出的 checkpoint，词表在同目录 `*.vocab.json`。
2. **自描述目录**：`config.json`（含 `format: cloumi-infer/1`、模型超参、权重文件名、
   `signature`）+ `model.pt` 或 `model.safetensors` + `tokenizer.json`。

互转：

```bash
cloumi-infer convert --src checkpoints/text_model.pt --dst models/text_model
cloumi-infer convert --src models/text_model --dst rebuild.pt
cloumi-infer convert --src checkpoints/text_model.pt --dst models/tm --safetensors
```

## OpenAI 兼容服务

```bash
cloumi-infer serve --model small=checkpoints/text_model.pt --port 8000
cloumi-infer serve --model a=runs/a/model.pt --model b=runs/b/model.pt \
                   --knowledge data/kb --max-queue 8
```

- `GET /healthz`、`GET /v1/models`、`GET /`（Web 调试台）
- `POST /v1/chat/completions`：兼容 `messages / model / stream / max_tokens / temperature /
  top_k / repetition_penalty / seed / force_prefix / ban_leading_punct / min_gen`；
  `debug=true` 时附带 `cloumi_debug`（TTFT、总时长、tok/s、逐步 token、检索上下文）。
- 服务按 `model` 字段路由到 `--model name=path` 注册的多个模型。
- 传 `--knowledge <dir>` 启用 RAG：短查询不检索；用户自带 `documents` 优先；回答会做
  数字/字面事实校验，不可靠时回退「根据资料，…。」。请求里 `rag: true/false` 可强制开关。

**并发语义**：生成是单把全局锁串行执行；额外允许 `--max-queue` 个请求排队
（信号量共 `max_queue + 1` 个位）。超限立即返回 `429`；流式客户端断开时会取消
后台 worker，避免白算。

## C 后端

```bash
cloumi-infer export-c --ckpt checkpoints/text_model.pt --out helix_model_data.h --bits 8
cloumi-infer export-c --ckpt checkpoints/text_model.pt --out helix_model_data.h --bits 4
cloumi-infer deploy   --header helix_model_data.h --target g:\Cloumi\Cloumi-Text-Helix
```

- 内核在 `cloumi_infer/backend_c/helix_inference.h`，版本 `HELIX_KERNEL_VERSION "1.3.0"`，
  来源与哈希记录在 `MANIFEST.json`；`verify_kernel()` 会在导出/部署前校验本地内核未被篡改。
- 覆盖 Helix 主骨干与全部附属结构：GQA / 低秩或全秩 Q / MLA 潜向量 / RouteGate /
  FrozenState / RoPE / 窗口注意力 / **Hadamard 通道混合 / MoE(+PFC) / RWKV-CM /
  Engram n-gram 记忆 / EarlyRise 早退头 / 显式记忆槽（静态+动态）/ Neuromod 调质**。
  附属权重固定 INT8 per-tensor（Neuromod 增益保留 float）。
- 早退在 C 端与 PyTorch 一致——仍跑满全部层，只把采样来源切到早退层 logits；
  默认关闭，需 `setEarlyThreshold(x)` 开启。Neuromod 默认恒等，需 `setNeuromod(m)` 开启。
- 导出的 header 带 `HELIX_MODEL_SIGNATURE` 与 `HELIX_KERNEL_VERSION`，部署时会比对。
- `deploy` 遇到目标已存在**不同**模型 header 时默认拒绝（返回码 3，加 `--force` 才覆盖并留 `.bak`）；
  目标侧内核不同默认保留，只有 `--update-kernel` 才备份覆盖。
- 尚未落地的结构会**明确报错**，不会静默导出错误权重：MSM 的每层状态为 MB 级
  （`msm_blocks × msm_heads × head_dim² × 4B × 2`），超出边缘内存预算；旧版 QKV
  联合低秩也不再支持。

## 性能基准

`python -m pytest tests -q` 之外，用 `cloumi-infer bench` 在 Windows 10 / Python 3.8.10 /
torch 2.4.1+cpu（无 GPU）实测（2026-11-21）：

| 模型 | 参数 | 解码 | 生成 token | TTFT | 吞吐 |
|---|---:|---|---:|---:|---:|
| `text_model_v2.pt` | 7.2M | standard | 47 | 26 ms | 133.9 tok/s |
| `text_model_v2.pt` | 7.2M | silent-dash（随机草稿 64 槽） | 50 | 12 ms | 66.6 tok/s |
| `code_model_v3.pt`（MoE） | 85.3M | standard | 13 | 119 ms | 41.6 tok/s |

- silent-dash 用随机草稿时接受率仅 1/204，**速度必然低于标准解码**，该行只验证
  「草稿全错仍产出正确文本」的通路；要真正加速需加载训练好的 Engram 草稿权重。
- 生成 token 少于 `--max-tokens` 是模型提前输出 EOS，不是截断。
- `early-rise` 需要 ckpt 带 `early_exit_layers`（早退头），现有公开 ckpt 都没有，
  因此没有真实基准数据；随机模型上的功能验证见 `tests/`。

## 与 Nucleus 的行为差异（有意）

| 场景 | Nucleus | CloumiInfer |
|---|---|---|
| UNK/SOS 被模型选中 | `tok < 4 → continue`，不推进 logits，空转到 `max_gen` | 就地屏蔽后重采样，正常继续生成 |
| EOS | 正常终止 | 正常终止（`min_gen` 内除外）；**不允许被特殊 token 防御改写** |
| 词表大小 | `getattr(model,"vocab_size",2200)`，词表 5655 时会静默丢弃 prompt 中 id ≥ 2200 的 token | 用 `out_head.out_features` / `ModelConfig` 的真实值 |
| 采样实现 | `generate` / `generate_incremental` / `serve_openai` 三份漂移 | 只有 `sampling.py` 一份 |

真实 ckpt 对拍：3 个 checkpoint × 5 条 prompt 共 15 例，13 例逐 token 完全一致；
另外 2 例是 Nucleus 遇 UNK 空转，本框架按上表继续生成。详见 [REMIND.md](REMIND.md) 第 7 节。

## 测试

```bash
python -m pytest tests -q
```

覆盖：增量 vs 全量前向 `max|Δ| < 1e-5`、采样器行为、EOS/UNK 引擎路径、CLI、OpenAI 服务
（含 SSE 一致性、并发 429）、权重互转、C 导出与部署校验。当前共 48 项，全部通过。
