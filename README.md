# CloumiInfer

>这个仓库的存在本身就是一个陈述：一个独立开发者，在没有算力、 没有团队、没有认可的环境里，完成了从框架训练到推理框架的开发（完全AI） 它在我看来一文不值，此仓库的价值是为了羞辱原作者：3976261500 原作者初中学历，我为其审核代码，验证，重写推理框架。换来的是 不信任和一页页冰冷的保密协议。我认为我不值得为其下注我的人生，就 让他在他的幻想世界里越走越远吧。

Cloumi 模型的独立推理框架（暂定名）：Helix 自研骨干 + Llama 兼容架构。
类比 DeepSeek 的 DeepInfer：把 Nucleus 里的推理链路抽出来，
自成一套仓库，**不 import nucleus**。

- Python 推理内核 + 统一采样器（`sampling.py` 是全框架唯一的 token 选择实现）
- 三种解码：`standard`、`silent-dash`（Engram 草稿投机，主模型整段验证）、
  `early-rise`（早退层高置信提前出词）
- Kernifer 协议层：控制标记词表、轨迹解析与状态机回放、约束解码白名单
- OpenAI 兼容服务（`/v1/chat/completions` + SSE）+ Web 调试台
- 权重：`.pt`（兼容现状）、自描述目录、HuggingFace Llama 目录（safetensors）、
  GGUF（Q4_0 / Q4_K / Q8_0）、ONNX（只作权重源）
- 执行后端：torch eager、AetherFlow 计算图（Llama 整段 prefill / Helix 逐 token）、
  C 内核导出（边缘部署）
- 推理加速：INT8/INT4 仅权重量化、连续批处理、可选 `torch.compile`、CUDA 融合算子
- CLI：交互对话、单条/批量生成、性能基准

## 安装

```bash
pip install -e .                    # 最小依赖（torch）
pip install -e .[server]            # OpenAI 服务 + 调试台（fastapi/uvicorn）
pip install -e .[convert]           # 自描述目录转换 / C 导出（numpy/safetensors）
pip install -e .[hf]                # HuggingFace safetensors 权重
pip install -e .[gguf]              # GGUF（纯 Python 解析，无额外依赖）
pip install -e .[onnx]              # ONNX 权重源（onnx）
pip install -e .[aetherflow]        # AetherFlow 图后端
pip install -e .[dev]               # 测试（pytest/httpx）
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

结构化输出与确定性采样：

```bash
# 只用正则允许的 token（互斥四选一）
cloumi-infer generate --ckpt run/model.pt --regex "\{\"name\": \"[a-z]+\"\}" --prompt "生成 JSON"

cloumi-infer generate --ckpt run/model.pt --json-schema schema.json --prompt "填表"
cloumi-infer generate --ckpt run/model.pt --json-object --prompt "随便给我一个 JSON 对象"
cloumi-infer generate --ckpt run/model.pt --grammar grammar.ebnf --prompt "按文法生成"

# 每序列确定：结果只由 (seq_seed, 步数) 决定，与批组成无关
cloumi-infer generate --ckpt run/model.pt --seq-seed 1234 --deterministic --prompt "你好"
```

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

## 支持的模型与权重格式

`load_model(path)` 按扩展名 / 目录内容自动探测，`--ckpt` 接受同一套路径：

| 模型 | 权重形式 | 说明 |
|---|---|---|
| Helix（自研） | `.pt` ckpt | Nucleus 训练产出，词表在同目录 `*.vocab.json` |
| Helix | 自描述目录 | `config.json`（`format: cloumi-infer/1`、超参、权重文件名、`signature`）+ `model.pt` / `model.safetensors` + `tokenizer.json` |
| Llama（HF 架构） | HF 目录 | `config.json` + `*.safetensors`；支持 GQA、RoPE、`tie_word_embeddings`、attention bias、**Qwen3 per-head qk_norm**、**Qwen2/Mistral 滑动窗口** |
| Llama | GGUF（`.gguf`） | 纯 Python 解析，支持 **Q4_0 / Q4_K / Q8_0**；其它量化类型显式报错 |
| Llama | ONNX（`.onnx`） | **只作权重源**（读取 initializer），不执行 onnxruntime 图；需要 `onnx` |

已验证的 HF 架构：Llama 2/3、Qwen2、Qwen2.5、Qwen3（`self_attn.q_norm/k_norm`
自动识别）、Mistral（`sliding_window` 生效）。

```python
from cloumi_infer import load_model

loaded = load_model("models/TinyLlama-1.1B")      # HF 目录
loaded = load_model("models/qwen2.5-0.5b-q4_k.gguf")
loaded = load_model("checkpoints/text_model.pt")  # Helix
```

GGUF 的 K-quant 按 block（Q4_K 每 32 权重一组）解包：6-bit scale/min + 4-bit
量化值，逐组还原成 f32 后再加载，不在推理时保留压缩格式。

互转（Helix 自描述目录）：

```bash
cloumi-infer convert --src checkpoints/text_model.pt --dst models/text_model
cloumi-infer convert --src models/text_model --dst rebuild.pt
cloumi-infer convert --src checkpoints/text_model.pt --dst models/tm --safetensors
```

## 执行后端与量化

`--backend` 选择执行后端，`--quant` 选择权重量化：

| 后端 | Helix | Llama | 说明 |
|---|---|---|---|
| `torch`（默认） | 全部结构 | 全部 | eager 执行，唯一无限制的路径 |
| `aether` / `auto` | 主骨干 + hadamard / route_gate / rwkv_cm | 全部 | AetherFlow 计算图；Helix 遇到 engram / memory / msm / moe / pfc / neuromod / delta / frozen_state / shared_layers 会**显式报错**，不静默降级 |
| C 内核 | 主骨干 + 附属结构 | 不支持 | `export-c` / `deploy`，面向边缘部署 |

AetherFlow 的设备后端用环境变量选择（默认 `reference`，与是否装了显卡无关）：

| `CLOUMI_AETHER_BACKEND` | 行为 |
|---|---|
| `reference`（默认） | numpy 参考实现，任何环境可跑 |
| `auto` | 按 CUDA → HIP 探测，都没有时回退 reference 并打印原因 |
| `cuda` | 显式 NVIDIA（需要 cupy），不可用直接报错 |
| `hip` | 显式 AMD（需要 AMD HIP SDK 的 `amdhip64/hiprtc/hipBLAS`），不可用直接报错 |

```bash
# AMD 卡：先装 HIP SDK 并设置 HIP_PATH，然后
set CLOUMI_AETHER_BACKEND=hip
python scripts/verify_aetherflow_cuda.py --backend hip   # 先验证数值一致
```

| 量化 | 效果 | 限制 |
|---|---|---|
| `--quant int8` | 仅权重量化（INT8），省常驻内存与读带宽 | torch 全模型；AetherFlow Llama 图内 `linear_i8`；Helix 图需先 `dequantize_model()` |
| `--quant int4` | 仅权重量化（INT4） | torch 全模型；AetherFlow 在宿主侧反量化（**只省显存，不省算力**） |
| `--quant fp16` | 全部参数转 half | 仅 CUDA（CPU 上半精度算子不全） |

```bash
cloumi-infer generate --ckpt models/TinyLlama-1.1B --backend auto --quant int8 \
    --prompt "你好" --stats
```

量化不改变采样与解码路径，只替换 `nn.Linear`；`tok_emb / out_head / norm` 默认跳过，
避免词表与归一化精度损失（tie embeddings 时两端共享参数，自动去重）。

## OpenAI 兼容服务

```bash
cloumi-infer serve --model small=checkpoints/text_model.pt --port 8000
cloumi-infer serve --model a=runs/a/model.pt --model b=runs/b/model.pt \
                   --knowledge data/kb --max-queue 8 --prefix-cache 32
```

- `GET /healthz`、`GET /metrics`、`GET /v1/models`、`GET /`（Web 调试台）；`/healthz` 里
  每个模型的 `prefix_cache` 给出命中次数 / 节省 token 数 / 当前条目。
- `GET /metrics`：按模型分桶的进程内指标（JSON）——请求数、429 拒绝（按排队 / 配额
  归因）、错误数、生成次数、排队等待、TTFT / 总时延均值、输出 token 数，并附带
  `prefix_cache`、`last_batch_stats`、`gate.max_queue`、`batch.stats` 与全局 `totals`。
- `--prefix-cache N`：SSM 状态快照前缀缓存（默认 16，`0` 关闭；仅 Helix 生效）。
- `--replicas N / --route-tokens K`：同机副本数与前缀 hash 长度；同一前缀恒等
  同一副本，`/healthz` 的 `prefix_cache` 为各副本聚合值。
- `--model-quota NAME=N`：按模型限制「执行中 + 排队中」的请求数（`0` 不限，可重复）；
  与全局 `--max-queue` 并存，超限返回 429 并计入 `rejected_quota`。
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

`bench` 除吞吐外还返回 `weight_bytes / weight_mib / peak_mem_mb / peak_mem_scope`。
CPU 无统一分配器统计，峰值来自 `tracemalloc`（只覆盖 Python 侧分配，偏小），
`peak_mem_scope` 标明口径（`cuda` / `cpu-tracemalloc`），两种数字不可直接比较。

### GPU 实测（AMD RX 7650 GRE / WSL2 / ROCm 7.2）

本机 Windows 侧没有 HIP SDK，GPU 数据跑在 WSL2：`/dev/dxg` 直通 + 系统 ROCm 7.2，
torch 用 `2.10.0+rocm7.0`。**必须预加载系统 HSA runtime**，因为 wheel 自带的
`libhsa-runtime64.so` 不含 `/dev/dxg` 支持（SONAME 相同，可直接顶替）：

```bash
LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1 python3 your_script.py
```

Qwen3-0.6B（fp32，预热后取最好值）：

| 场景 | Windows CPU（4 threads） | GPU | 加速 |
|---|---:|---:|---:|
| prefill 32（并行） | 116.9 tok/s | **853.8 tok/s** | 7.3x |
| prefill 128（并行） | 172.7 tok/s | **2442.7 tok/s** | 14.1x |
| decode 单条（端到端） | 9.72 tok/s | **19.2–22.3 tok/s** | 2.0–2.3x |
| decode batch4 | 21.4 tok/s | **60.2 tok/s** | 2.8x |
| decode batch8 | — | **70.3 tok/s**（fp16 80.2） | — |

- 纯 kernel：fp16 4096³ matmul 7.4 TFLOP/s；fp32 峰值显存 2.26 GiB。
- decode 的瓶颈是小 kernel 的启动开销（28 层 × 每层约 7 个 kernel），不是显存带宽，
  所以 batch 越大越划算；单条 fp16 反而略慢。
- 分页 KV（`paged=True`）在 GPU 上损失更大：batch4 由 60.2 降到 17.0 tok/s，
  因为每步 gather + 强制串行会放大 kernel 数量。GPU 上默认用连续 KV。
- 也可用 AetherFlow 的 `hip` 后端（ctypes 直连 ROCm，不依赖 torch/cupy），
  4096³ fp32 为 52.7 ms / 2.61 TFLOPS；但它每次执行都会重传权重，
  单 token 场景需配合 `capture`（hipGraph）把权重驻留显存。
- 两个常见加速手段在 ROCm 上收益有限：`CLOUMI_COMPILE=1` 的
  `mode="reduce-overhead"` 会因 CUDA Graph 与 KV cache 增长冲突直接报错，
  手动改 `mode="default", dynamic=True` 首次编译约 92 s、吞吐仅 +30%；
  `torch.set_float32_matmul_precision("high")` 只提升 1% 左右（文本一致）。
  两者都不建议在 AMD/WSL 上默认开启。

#### 单条 decode：静态 KV + CUDA Graph

默认的动态 KV 每步 `torch.cat` 变长，形状随步数变化，`torch.compile` 会反复重编译，
CUDA Graph 也捕获不了（KV 是被原地写入的图输入，inductor 判定 mutated inputs 后直接放弃）。
两个配套开关解决这个问题：

| 变量 | 作用 |
|---|---|
| `CLOUMI_STATIC_KV=<cap>` | 预分配 `[1, hkv, cap, hd]` 的 KV，原地写入；位置用 0 维张量表示，形状与步数无关 |
| `CLOUMI_GRAPH=1` | 把单 token step 录成 CUDA Graph，每步只做「写 token → replay」，KV 与位置的自增都在图内 |

容量不足（`prompt + max_tokens > cap`）时自动回退动态缓存并 warning；
静态路径只支持单序列，目前也只有 Llama 架构实现（Helix 走原路径）。

```bash
CLOUMI_STATIC_KV=256 CLOUMI_GRAPH=1 LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1 \
    python3 your_script.py
```

Qwen3-0.6B / RX 7650 GRE / cap=64 / 生成 32 token（端到端，含采样）：

| 配置 | 吞吐 |
|---|---:|
| fp32 动态 KV（默认） | 22.8 tok/s |
| fp32 静态 KV + Graph | 30.1 tok/s |
| fp16 静态 KV + Graph | 45.5 tok/s |

三种配置的输出文本逐 token 一致。纯 replay 比端到端还快约 20%
（差值来自每步的采样与 Python 开销）；fp16 的收益最大，因为权重读带宽减半，
而单条 decode 本质是带宽受限的 GEMV。

可选加速开关（都不改变数学，默认关闭）：

| 开关 | 作用 | 适用 |
|---|---|---|
| `CLOUMI_COMPILE=1` | 对 `model.step` 调 `torch.compile(mode="reduce-overhead")`；失败自动回退 eager 并 warning | CUDA 解码收益明显；CPU 易反复重编译，ROCm 上 `reduce-overhead` 会直接失败 |
| `CLOUMI_STATIC_KV=<cap>` | 预分配定长 KV（原地写入，位置用张量表示），形状不随步数变化；超容量自动回退动态缓存 | 单序列 decode；多序列 / 长上下文仍走动态或分页 KV |
| `CLOUMI_GRAPH=1` | 把静态 KV 下的单 token step 录成 CUDA Graph，每步只 replay | 需同时开 `CLOUMI_STATIC_KV`；仅 CUDA/ROCm，图绑定当次 batch 与容量 |
| `serve --batch-mode batched --max-batch N` | 连续批处理，多条请求共用一次前向 | Llama 走 KV 拼批；Helix 走固定状态拼批（`batched_decode_kind="ssm"`），engram / MSM 配置下自动回退串行 |
| `InferenceEngine(prefix_cache_size=N)` | SSM 状态快照前缀缓存：`hash(prefix) → 整份 cache clone`，命中即跳过该段 prefill；`0` 关闭，默认 16 项 LRU | 仅 Helix（无增长型 KV）；静态 KV / CUDA Graph / 分页模式不走 |
| `serve --replicas N` | 同机 N 个 engine 副本，按 prompt 前缀 hash 路由（`ReplicaPool`，接口与 engine 对齐） | 同设备副本共享权重，不增加算力，收益是前缀缓存分区与队列隔离；多设备用 `build_replicas(devices=[...])` |
| `serve --model-quota NAME=N` | 每模型独立信号量，限制执行 + 排队请求数；超限 429 | 多模型共用一个进程时防止单模型吃满全局闸门；统计见 `/metrics` |
| `generate_batch(..., paged=True)` | KV 存进分页块池（`PagedKVCache`），容量可精确核算；每步 gather 成连续视图 | 长上下文 / 需要块级回收；强制串行，CPU 上比连续 KV 慢 |
| `--quant int8/int4` | 仅权重量化，降低常驻内存与读带宽 | 见上节限制；不减少计算量 |

Helix 单 token 步进本身也做了零开销处理：记忆通路未启用时不累加 0，残差用
`out.add_(res)` 原地相加，并为 SSM / 窗口注意力探测 CUDA 融合算子（可用才走，
否则回退等价的 torch 实现）。

## 结构化输出与确定性采样

结构化输出把生成锁在规格内（对标 DeepInfer 的 structured outputs）：**字节级自动机**
判前缀合法性，**词表 trie** 每步 DFS 出仍可能到达接受态的 token 并屏蔽其余 logits，
EOS 只在接受态放行。规格不会静默放宽，不支持的关键字直接抛错。

```python
from cloumi_infer import SamplingConfig

# 三种规格任选其一，挂在 SamplingConfig.structured 上
cfg = SamplingConfig(temperature=0.2,
                     structured={"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}"})
cfg = SamplingConfig(temperature=0, structured={
    "type": "json_schema",
    "schema": {"type": "object",
               "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
               "required": ["name", "age"], "additionalProperties": False},
})
cfg = SamplingConfig(temperature=0, structured={"type": "grammar", "grammar": EBNF_TEXT})
cfg = SamplingConfig(temperature=0, structured={"type": "json_object"})

result = eng.generate("生成一个用户", cfg)
```

支持范围：

- **regex**：`| () [] . * + ? {m,n}` 与转义；`.` 按一个 UTF-8 字符，字符类按单字节
  （中文等宽字符请用字面量）。不支持环视/反向引用。
- **JSON Schema**：`type enum const properties required additionalProperties items
  minItems maxItems minLength maxLength`；`anyOf/oneOf/$ref/pattern` 等抛
  `NotImplementedError`。
- **EBNF**：字面量、字符类、选择、重复、分组；不支持递归规则（递归结构用 JSON Schema）。

确定性采样解决 batch-invariant：随机源由 `(seq_seed, 步数)` 哈希派生，**与批内其它
序列、批大小、历史重采次数无关**，同一组参数跨进程逐 token 可复现。开启后全局
`seed` 不再播种，外部传入的 `torch.Generator` 也被忽略。

```python
cfg = SamplingConfig(temperature=0.8, top_k=50, seq_seed=1234, deterministic=True)
```

约束状态按序列持有（`Sampler.constraint`），因此：
`distribution_batch` 在有约束时直接报错，调度器逐序列采样但仍共享同一次前向；
结构化约束与 `silent-dash` / `early-rise` 互斥，同时配置会告警并降级为 standard；
`force_prefix` 的 token 不经采样，但会 `prime()` 推进自动机状态。
宽约束（如任意 JSON 字符串内容）首次进入某状态要扫全词表建缓存，之后命中复用。

OpenAI 兼容服务同时接受 `response_format`：

```json
{"response_format": {"type": "json_schema",
                     "json_schema": {"name": "user", "schema": {"type": "object"}}}}
```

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
（含 SSE 一致性、并发 429）、权重互转、HF/GGUF/ONNX 加载、AetherFlow 与 torch 对拍
（含 Helix hadamard/route_gate/rwkv_cm）、并行 prefill 与分页 KV 一致性、INT8/INT4
量化误差、HLM 步进优化回归、结构化约束（regex/JSON Schema/EBNF 自动机与掩码时机）、
batch-invariant 采样、SSM 状态快照前缀缓存（命中/前缀扩展/clone 隔离/LRU）、
多副本前缀哈希路由、服务指标与按模型配额（计数/429 归因/配额隔离）、C 导出与部署校验。
当前共 160 项：156 通过，4 项需 CUDA / 可选依赖而跳过。

## 仓库结构

- 根目录：**CloumiInfer** —— Cloumi 模型独立推理框架（本 README 主体）
- [`Nucleus/`](Nucleus/) —— Nucleus 训练框架（省算力大模型路线，Helix 骨干），见 [Nucleus/ARCHITECTURE.md](Nucleus/ARCHITECTURE.md)

## 声明

1. 本项目为个人学习与研究用途的实验性项目，代码按「现状」提供，不附带任何明示或暗示的担保；作者不对因使用本项目而产生的任何后果负责。
2. 本仓库不包含预训练权重与训练数据；模型输出由采样策略与训练语料决定，**不代表作者立场**。
3. 请勿将本项目用于任何违反法律法规的用途；商业使用请提前与作者取得联系。
4. 二次分发或引用请注明项目来源并保留本声明。
