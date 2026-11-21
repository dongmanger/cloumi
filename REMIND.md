# CloumiInfer 交接文档（REMIND）

> 名字为暂定名，后续可改；改名后需同步 pyproject / 包目录 / README。

## 1. 目标

把 Nucleus 里的**推理链路**独立成一个自包含的推理框架，定位类比 DeepSeek 的 DeepInfer：

- 只依赖 `torch + numpy + fastapi/uvicorn`，**不 import nucleus**；
- 训练代码一律不进来（保留 forward 仅用于预填充与对拍）；
- 一套采样器、一套 cache 契约、多种后端（Python torch / C 内核）。

## 2. 已确认的决策（2026-11-20）

| 决策点 | 结论 |
|---|---|
| 位置 | `g:\Cloumi\CloumiInfer`，独立 git 仓库 |
| 自包含度 | **完全自包含**：复制模型定义，裁剪训练部分 |
| 能力范围 | Python 内核+统一采样 / OpenAI 服务+SSE+Web 调试台 / C 内核与量化导出 / CLI 与批量评测 |
| 权重格式 | 同时支持 `.pt`（兼容现状）与自描述目录（`config.json + tokenizer + 权重`） |

## 3. 源码映射（Nucleus → CloumiInfer）

| 来源 | 目标 | 处理方式 |
|---|---|---|
| `nucleus/text/helix.py` | `cloumi_infer/model/helix.py` | 复制，import 改为本地 backend；后期裁掉训练专用分支 |
| `nucleus/text/backend.py` | `cloumi_infer/backend.py` | 复制，只保留 torch 后端（AetherFlow 分支移除或保持惰性） |
| `nucleus/text/msm.py` | `cloumi_infer/model/msm.py` | 复制（推理需要 `step/init_state`） |
| `nucleus/text/neuromod.py` | `cloumi_infer/model/neuromod.py` | 复制 |
| `nucleus/text/ssm_fused.py` | `cloumi_infer/model/ssm_fused.py` | 复制（可选 fused 路径） |
| `nucleus/text/window_attn_fused.py` | `cloumi_infer/model/window_attn_fused.py` | 复制 |
| `nucleus/text/vocab.py` | `cloumi_infer/tokenizer.py` | 复制（ByteVocab + BPE） |
| `train.py: generate / generate_incremental / _sample_min_p` | `cloumi_infer/sampling.py` + `engine.py` | 重写为单一实现 |
| `serve_openai.py` | `cloumi_infer/server/app.py` | 重写：并发控制 + 统一采样 |
| `serve.py` | `cloumi_infer/server/legacy.py`（可选） | 调试台迁移到 FastAPI 静态页 |
| `web/index.html` | `cloumi_infer/server/static/index.html` | 复制后改 API 路径 |
| `nucleus/text/rag.py` + `kb.py` + `arith.py` | `cloumi_infer/rag/` | 可选模块，server 按需启用 |
| `nucleus/text/quantize.py` + `c_serialize.py` | `cloumi_infer/export/quantize.py` | 复制 |
| `export_helix.py` | `cloumi_infer/export/header.py` | 重构为函数式 |
| `nucleus/text/helix_inference.h` | `cloumi_infer/backend_c/helix_inference.h` | **不要用仓库旧版**，见第 5 节 |
| `deploy_esp32.py` | `cloumi_infer/backend_c/deploy.py` | 重写：加 sha256/版本校验，禁止静默覆盖 |

## 4. 实际目录结构（P1 采用平铺，验证稳定后再拆 model/ 子包）

```
CloumiInfer/
├── cloumi_infer/
│   ├── backend.py           # 从 nucleus 复制的后端抽象（仅 torch）
│   ├── helix.py             # 模型定义（forward + step + create_cache + from_checkpoint）
│   ├── msm.py neuromod.py ssm_fused.py window_attn_fused.py
│   ├── tokenizer.py         # 由 vocab.py 复制（ChineseVocab/ByteVocab/BPEVocab）
│   ├── rag.py kb.py arith.py quantize.py c_serialize.py
│   ├── config.py            # ModelConfig（含 signature() 供 C 后端校验）
│   ├── sampling.py          # 唯一采样实现（PAD/UNK/SOS 屏蔽 + min-p + rep + 首标点 + min_gen）
│   ├── engine.py            # InferenceEngine / Session / GenerationResult / bench
│   ├── registry.py          # load_model / load_vocab（.pt 或自描述目录）
│   ├── convert.py           # .pt <-> 自描述目录互转
│   ├── export.py            # 量化 + 生成 helix_model_data.h
│   ├── cli.py               # chat / generate / bench / serve / convert / export-c / deploy
│   ├── server/
│   │   ├── app.py           # OpenAI 兼容 + SSE + 并发闸门
│   │   ├── rag_flow.py      # 检索增强 + 事实校验（ground_answer）
│   │   └── static/index.html# Web 调试台
│   └── backend_c/
│       ├── helix_inference.h# 新版内核（1.2.0，源自 Cloumi-Text-Helix 部署副本 + 附属结构）
│       ├── MANIFEST.json    # 上游/本地 sha256 与版本
│       └── deploy.py        # 冲突检测 + 校验 + 备份
├── tests/                   # test_parity / test_cli / test_server / test_convert / test_export
├── REMIND.md
├── README.md
└── pyproject.toml
```

关键 API（已实现，勿改签名）：

```python
eng = InferenceEngine(model, vocab, device="cpu", vocab_size=None)
r = eng.generate(prompt, SamplingConfig(...))          # -> GenerationResult
for delta in eng.generate(prompt, cfg, stream=True):   # 增量文本
    ...                                                 # 最后一项为 {"__result__": GenerationResult}
eng.bench(prompt, max_tokens=64, repeats=3)             # -> dict
loaded = load_model(path, vocab_path=None, device="cpu")# -> LoadedModel(model, vocab, config, path, vocab_size)
```


## 5. 已知坑（必须处理，勿重犯）

1. **C 内核分叉**：`Nucleus/nucleus/text/helix_inference.h`（30KB）是旧版；部署副本
   `g:\Cloumi\Cloumi-Text-Helix\helix_inference.h`（35.5KB）才是含
   `rep_penalty / min_p / ban_leading_punct / anneal_enabled(false)` 的新版。
   迁移时**以部署副本为准**，并加 `HELIX_KERNEL_VERSION` 宏 + sha256 校验；
   deploy 脚本禁止无提示覆盖。
2. **采样三份实现漂移**：`generate`、`generate_incremental`、`serve_openai.generate_stream`
   行为不一致（后者缺 min-p 与首标点屏蔽）。新框架只允许 `sampling.py` 一份。
3. **模型定义依赖 `B.torch` / `B.F` 抽象**：复制 `helix.py` 时保持 `from . import backend as B`
   形式，最小化数学改动，对拍通过后再裁剪。
4. **EarlyRise 在推理时不早退**：`step_with_exits` 仍跑满全部层，不提供加速。
   新框架要么实现动态早退，要么不暴露该 API。
5. **`frozen_state` 长序列误差累积**：长文本评测时默认关闭。
6. **服务层 `LOCK` 包住整段生成**：并发请求串行。新框架需显式写清并发语义（队列/拒绝）。
7. **Windows + ROCm 环境**：Nucleus 文档记录的运行方式是
   `/opt/rocm-env/bin/python`（WSL），Windows 侧无 GPU。
8. **`HelixLM` 没有 `vocab_size` 属性**：Nucleus 的 `train.py` / `serve*.py` 都用
   `getattr(model, "vocab_size", 2200)` 兜底，实际词表 5655 时会把 prompt 中
   id ≥ 2200 的 token **静默丢弃**（真实 ckpt 上会导致同一 prompt 生成质量骤降）。
   本框架从 `out_head.out_features` / `ModelConfig` 取真实大小。上游值得修。
9. **特殊 token 防御必须放行 EOS**：`tok < 4` 的统一重采样会把 EOS 也改写掉，
   模型想停却停不下来（真实 ckpt 对拍 4/15 用例输出了本该终止的回答）。
   现在只对 PAD/UNK/SOS/越界重采样，EOS 直接退出，并有回归测试
   `test_engine_stops_at_eos`。
10. **Nucleus 的 `tok < 4 → continue` 是死循环**：`generate_incremental` 遇到 UNK/SOS
    时既不推进 logits 也不退出，直到 `max_gen` 耗尽。本框架改为屏蔽后重采样
   （`test_engine_resamples_unk`），这是**有意差异**。
11. **SilentDash 草稿权重不在主 ckpt 里**：Nucleus 训练时临时构建 EngramDraft，
    保存 ckpt 时不写草稿表。推理端要么单独 `--draft` 加载，要么 `--draft-slots N`
    随机初始化（只验证通路，CPU 上全量验证比逐 token 解码更慢，实测 129→88 tok/s）。
12. **Kernifer ckpt 的结构超参在 `meta` 子字典里**：`registry.load_model` 与
    `HelixLM.from_checkpoint` 已摊平 `ckpt["meta"]`；早期 `kernifer_sft.pt` 连 meta
    都不全（缺 embed 等），需从原始 Pro 权重补，加载前报 KeyError 属预期。
13. **协议模型输出常写错标记**：`</step` 当 `<step`、`<|back node=` 当 `to=`、
    `<|ans to=3|>` 不带答案文本。`replay` 对前两者容错并记录其余到 `errors`；
    45M 原型答案槽经常为空，属基座能力问题（DESIGN.md 6.5 已记录）。
14. **附属权重固定 INT8 per-tensor**：MoE 专家 / PFC / RWKV-CM / Engram 表 /
    早退头 / Memory 槽不走主干 INT4 per-channel 打包（避免混合精度打包冲突）。
    MoE 的 `w1/w2` 导出时转置为 `[out][in]` 以匹配 C 的 `y = W @ x`。
    Neuromod 的 gain/bias 只有 4×D，保留 float。
15. **MoE / RWKV-CM 之后仍要过 `out_proj`**（只有 Hadamard 的 `out_mix` 替代
    `out_proj`）。PFC 的 `pfc_sum / pfc_n` 是**全层共享**累加器（PyTorch step
    用同一个 cache 键），C 端不能按层分开，否则 logits 与 Python 不一致。
16. **EarlyRise 在 C 端不省层计算**：与 `step_with_exits` 一致，仍跑满全部层，
    只把采样来源切到早退层 logits；多个早退层按层序取第一个达标者。
    默认 `early_threshold = -1`（关闭），需调用 `setEarlyThreshold(x)` 开启。
17. **C 内核未编译验证**：本机无 g++/clang，只做了导出文本断言；改内核后
    必须同步 `backend_c/MANIFEST.json` 的 sha256/bytes（现在 1.3.0）。
    另：`HX_MEM_POOL_SIZE` 默认 1MB，开 MoE/Engram/Memory 且词表大时需按需调大。
18. **Memory 的静态槽内存布局必须按 view 重解释**：`static_k/static_v` 是
    `[n_static, dim]` 参数，PyTorch 用 `view(H, S, hd)` 重解释连续内存，
    所以 C 端下标是 `(h*S + s)*hd + j`；动态槽才是 `[M, D]` 行主序的
    `m*D + h*hd + j`。两者混用会让 logits 全错。动态槽写入用
    `seq_len % mem_stride == 0`，读取只对 `m < mem_n` 的槽做 softmax。
19. **Neuromod 在推理默认恒等**：`m=None` 时 `mod_scale` 直接返回原值，
    所以 C 端未调用 `setNeuromod()` 与 PyTorch 完全一致。ACh 维（index 2）
    会被逐 token 余弦新奇度覆盖；`nd_prev` 与 PyTorch `cache["prev_x"]` 同口径，
    每层都会覆盖（不是每 token 只写一次）。
20. **MSM 不做 C 端**：每层状态 `msm_blocks × msm_heads × head_dim² × 4B × 2`
    默认就是 MB 级，边缘设备放不下；导出时显式 `NotImplementedError` 并给出估算。
21. **HF 词表不能复用 `BPEVocab`**：后者把 id 从 4 起重排，会与 `out_head` 行序错位。
    HF 目录 / GGUF 内嵌词表统一走 `HFBPEVocab`（完全保留原始 id，只做 byte-level
    映射 + merges 合并）。非 BPE（Unigram/SentencePiece）显式 `NotImplementedError`。
22. **tied 模型 HF 不存 `lm_head.weight`**：`load_state_dict(strict=False)` 会把
    `out_head.weight` 报 missing。三个加载器都按 `cfg.tie_word_embeddings` 过滤该键
    （GGUF 用「有无 `output.weight`」判定 tie）。
23. **GGUF dims 是反序的**（最内层在前），必须 `tuple(reversed(dims))`；数据区起点是
    header 末尾向上对齐到 `general.alignment`（默认 32）。块内布局、Q4_K 的 6-bit
    scale/min 打包都按 llama.cpp 原格式，测试用合成 GGUF 逐字节校验。
24. **safetensors 不接受共享存储**：`tie_word_embeddings=True` 时 `save_file` 会报错，
    导出/测试前先 `.clone()`（真实 HF 权重本身不会共享）。
25. **未实现的 GGUF 量化类型必须提前报错**：Q5_x / Q6_K / Q2_K 等只保留在类型表里
    用于报错，`GGUFReader` 解析 header 时即抛 `NotImplementedError`，不要等到
    反量化才炸（否则会先 reshape 出错，错误信息误导）。
26. **ONNX 只当权重容器**：只读 `graph.initializer`，超参优先取同目录 `config.json`，
    缺失时按张量形状推断；不引入 onnxruntime，也不执行 ONNX 图。
27. **AetherFlow 算子参数必须用关键字**：`g.reshape(x, shape=(...))`、
    `g.slice(x, dim=..., start=..., stop=...)`、`g.broadcast_to(x, shape=...)`、
    `g.transpose(x, perm=...)`。位置参数会被当成第二个输入，报「接受 1 个输入，
    收到 2 个」。`g.concat(a, b, axis=...)` 是可变参数，不能传 list；
    `g.embedding(table, ids)` 表在前。
28. **Helix 只有 S=1 的 step 图**：SSM 是跨 token 递推，状态无法从整段 forward
    一次导出，所以 `AetherCausalLM.prefill` 在宿主逐 token 循环；对外结果与
    torch 一致，但没有 `has_native_prefill`。Llama 仍是整段 prefill 图，按
    `(batch, seq, kv_len)` 分桶缓存。
29. **Helix 的 `ssm.a` 是派生常量**：`a = -exp(A_log)[arange(D)*S//D]` 与输入无关，
    在 `flat_helix_weights` 里预计算成普通权重输入（`w.layers.i.ssm.a`），
    不放进图里算，省一次 exp/索引。
30. **稳定 softplus 需要一个 `one` 图输入**：`max(x,0)+log(exp(-|x|)+1)` 里的 1
    若写成常量会依赖构图 API 的常量语义；这里把 `one` 作为标量输入喂入，
    数值稳定且不依赖算子实现细节。
31. **图后端只支持主骨干 + 纯线性附属结构**：`qkv_rank>0`、`use_mla`、GQA、
    有无 RoPE、`hadamard / route_gate / rwkv_cm` 都已对拍通过；`memory / msm /
    moe / pfc / neuromod / engram / shared_layers / delta / frozen_state` 会在
    `AetherCausalLM` 构造时显式 `NotImplementedError`，避免「能跑但结果悄悄错」。
    Hadamard 的 1/D 归一化预先乘进可学习对角 `d`（图里只做蝶形加减，无标量除法）。
32. **`AetherCausalLM` 必须实现 `eval()` / `train()` 代理**：引擎构造时会调用
    `model.eval()`，只包 forward/step 会直接 AttributeError。
33. **CUDA 路径本机不可测**：`tests/test_aether_cuda.py` 在无 `torch.cuda` /
    构造不出 `CudaBackend` 时显式 skip；真机校验用
    `python scripts/verify_aetherflow_cuda.py`（`fallback=False`，失败报具体原因，
    打印 Llama/Helix 与参考后端逐位比较的最大误差）。容差 5e-3（f32）。
    无 GPU 时用 `--cpu-only`（图 vs 裸 torch 模型，容差 1e-4），`--structures`
    可选 baseline/hadamard/route_gate/rwkv_cm。
34. **CLI `--backend` 默认 `torch`**：显式 `aether` 时找不到 aetherflow 或结构不支持
    都直接报错；`auto` 才在缺失时回退 torch 并打印提示。不静默切换执行路径。
35. **aetherflow 是源码目录，不是 pip 安装包**：`cloumi_infer/aether/import_af()`
    先试 `import aetherflow` 并用 `hasattr(af, "Graph")` 校验，再依次尝试
    `CLOUMI_AETHERFLOW_PATH` 与 CloumiInfer 同级 `aetherflow/`（找到后插入
    `sys.path`）。不要用 `importlib.metadata`——`pip show` 找不到源码目录。
    本仓库对 aetherflow 只读，不修改对方一行代码。
36. **图里不做 gather / repeat / RoPE**：AetherFlow 图算子有限，RoPE 的 cos/sin
    在宿主侧用模型自带 `RotaryEmbedding` 预计算后作为图输入；cache 更新用
    `slice + concat` 左移实现，不引入可变状态。遇到无法等价表达的结构一律
    `NotImplementedError`（见第 31 条），不静默近似。
37. **AetherFlow 硬件后端要显式选**：`CLOUMI_AETHER_BACKEND=reference|auto|cuda|hip`
    （默认 `reference`，与有没有显卡无关；`auto` 按 cuda→hip 探测后回退）。
    本机是 **AMD Radeon RX 7650 GRE + torch 2.4.1+cpu**：`torch.cuda` 不可用、
    无 cupy / HIP SDK，所以已注册的 cuda/hip 后端都会构造失败（报找不到
    `amdhip64.dll`）。AetherFlow 的 hip 后端是 ctypes 直连 amdhip64/hiprtc/
    hipBLAS，**不依赖 torch 或 cupy**；Windows 上装 AMD HIP SDK 并设 `HIP_PATH`
    即可，装好后先跑 `python scripts/verify_aetherflow_cuda.py --backend hip`
    验证数值。注意图后端是宿主逐 token 驱动（每 token 一次图执行 + numpy 边界
    拷贝），小模型上图开销主导，只有中大规模模型 + GPU 才有明显收益。
38. **分页 KV 现在有两条路**：默认仍是连续 KV（最快）；`paged=True` 走
    `PagedCacheList`，KV 只存在块池里、每步 gather 成 `[B,H,L,hd]` 连续视图，
    模型只上报新增 KV 再 `flush` 落池。gather 本身很便宜（0.6B 上 -1.3%），
    但分页池按 rid 分配、**无法批内拼装**，调度器会强制串行；`max_seq` 超限
    仍抢占最早序列（丢弃 cache，需要时从头重算）。
39. **batched 只覆盖非流式**：服务端 `BatchRunner` 把窗口内同模型请求聚成一批
    调 `generate_batch`（一次返回整段）；SSE `stream=true` 仍逐条
    `generate(stream=True)`。因此 `--batch-mode batched` 对纯流式客户端不提并发，
    但输出与串行逐位一致。

## 6. 阶段计划

- [x] P0 骨架：git 仓库、pyproject、目录、`ModelConfig`
- [x] P1 Python 内核：复制模型定义 + `engine.py`（cache 契约）+ `sampling.py`
- [x] P2 对拍：全量 vs 增量逐 token 一致；对 Nucleus 原实现逐 token 一致
- [x] P3 CLI：`chat / generate / bench`
- [x] P4 服务：OpenAI 兼容 + SSE + Web 调试台 + 并发语义
- [x] P5 权重：`.pt` 加载 + `convert` 自描述格式
- [x] P6 C 后端：新版内核入库 + 导出 + deploy 校验
- [x] P7 文档与发布：README（含 2026-11-21 真机 CPU 基准）、`0.1.0`
- [x] P8 解码附属物：`silent-dash`（Engram 草稿 + 主模型整段验证）与
  `early-rise`（早退层置信度提前出词），接入引擎 / CLI / 服务（`decode_mode`）
- [x] P9 Kernifer 协议层：控制标记词表（注入式 `KerniferVocab`）、轨迹解析
  `parse_trace` / 状态机回放 `replay`、`KerniferRunner`、约束解码 `allowed_ids`
- [x] P10 C 后端补齐：MLA / MoE(+PFC) / RWKV-CM / Engram / Hadamard / EarlyRise
  的导出与内核（附属权重固定 INT8 per-tensor）
- [x] P11 C 后端补齐附属物：Memory（静态+动态槽）/ Neuromod（`setNeuromod`），
  内核 1.3.0；MSM 因每层 MB 级状态显式拒绝并给出估算
- [x] P12 主流模型与推理加速（M1–M6）：统一 `CausalLM` 契约 + Llama、HF/GGUF/ONNX
  权重、AetherFlow 图后端、KV 分页与连续批处理、INT8/INT4 仅权重量化、HLM 步进优化
- [x] P13 发布 `0.2.0`：optional deps（hf/gguf/onnx/aetherflow）+ README 四节

## 7. 对拍门槛（验收标准）

- 同一 ckpt、同一 prompt、`temperature=0` 时，新框架 `generate` 输出与
  `Nucleus/train.py:generate_incremental` **逐 token 完全一致**；
- 增量解码 vs 全量前向：logits max|Δ| < 1e-4（fp32 CPU）；
- C 内核：与 Python argmax 一致率 100%（沿用 golden 用例）。

### 实测结果（2026-11-20，Windows CPU）

3 个真实 ckpt（`checkpoints/text_model.pt`、`nucleus_helix_teacher.pt`、
`text_model_v2.pt`）× 5 个 prompt，共 15 例：

| 结果 | 数量 | 说明 |
|---|---|---|
| 逐 token 完全一致 | 13 | 其中最长 24 token 全等 |
| 不一致 | 2 | `nucleus_helix_teacher.pt` 的「写一个函数」「1+1等于几」：Nucleus 在第 15 步起遇到 UNK，`tok<4 → continue` 原地空转；本框架屏蔽 UNK 后继续生成 |

对拍时 Nucleus 侧需显式传 `vocab_size = out_head.out_features`，否则其
`getattr(model,"vocab_size",2200)` 会误过滤 prompt（见第 5 节第 8 条）。

## 8. 运行环境

```powershell
# Windows（仅 CPU 推理/服务）
python -m pip install -e .[server]
python -m cloumi_infer.cli chat --ckpt run/model.pt
```

本机实测环境：Python 3.8.10 + torch 2.4.1+cpu + **numpy 1.24.4**（已修复此前的
numpy 初始化失败）+ pytest 8.3.5 + fastapi/uvicorn/httpx。

2026-11-21 为「主流模型支持」新增（可选依赖，缺失时对应格式显式报错）：
`safetensors 0.5.3`（HF 权重）与 `onnx 1.17.0`（只解析 initializer，不装
onnxruntime）。本机仍无 CUDA，CUDA 路径测试需 `skipif`。

## 9. 进度记录

- 2026-11-20：完成需求对齐，创建独立仓库与交接文档。
- 2026-11-20：P0/P1/P2 完成 —— 模型定义自包含迁移（零 import 修改，因原文件全用相对导入）、
  `ModelConfig` / `sampling` / `engine` / `registry` 落地；`tests/test_parity.py` 全部通过
  （增量 vs 全量 max|Δ| < 1e-5）；提交 `66f55a3`。
- 2026-11-20：P3 CLI / P4 server / P5 convert / P6 C 后端 完成并各自提交：
  - CLI 7 个子命令；`generate` 支持 jsonl/txt 批量与 `--seed` 复现。
  - 服务：单把全局锁串行 + `BoundedSemaphore(max_queue+1)`，超限 429；
    流式断开用 `threading.Event` 取消 worker；有 RAG 资料时缓冲后做事实校验再分块推送。
  - 权重：`.pt <-> 自描述目录`（`config.json` + `model.pt/safetensors` + `tokenizer.json`）。
  - C：内核 1.1.0（sha256 `19dfa9db…8687`）入 `backend_c/`，`MANIFEST.json` 记录上游/本地哈希；
    `deploy` 冲突返回 3，目标内核默认保留，需 `--update-kernel` 才覆盖。
- 2026-11-20：真实 ckpt 对拍（见第 7 节）发现并修复 **EOS 被特殊 token 防御吞掉**的
  严重缺陷（4/15 用例表现为「该停不停」），补两条引擎级回归测试；全量 22 个测试通过。
- 2026-11-21：P8 解码附属物 —— `silent_dash_stream` / `early_rise_stream` 落地，
  `SamplingConfig` 增加 `decode_mode/gamma/early_threshold`，CLI（`--decode-mode/
  --draft/--draft-slots/--early-threshold`）与服务（请求体字段 + 400 预检）接入。
  `text_model_v2.pt` 实测：标准 16 token ≈129 tok/s；silent-dash + 随机草稿
  ≈88 tok/s、`accepted=0` 仍产出同样 16 token（验证「草稿全错仍正确」）；
  随机 HelixLM（`early_exit_layers=[1]`）验证早退两条分支。测试 31 passed。
- 2026-11-21：P9 Kernifer 协议层 —— `reasoning/{kernifer,protocol,runner}.py`；
  `KerniferVocab` 改为注入式（不 import Nucleus），`parse_trace` 容错
  `</step`、`back node=` 等真实模型写法，`replay` 记录错误而不中断；
  `Sampler.distribution` 应用 `allowed_ids`（与 PAD/UNK/SOS 屏蔽取交集，
  交集为空则忽略白名单）。`kernifer_human_v3.pt` 端到端：整条轨迹回放
  `nodes=6 / errors=0`，答案为空（45M 基座能力问题，非协议问题）。测试 43 passed。
- 2026-11-21：P10 C 后端补齐 —— `export.py` 支持 MLA / MoE(+PFC) / RWKV-CM /
  Engram / Hadamard / EarlyRise 的结构检测、量化、宏与权重；内核升级 1.2.0，
  新增 `moeFFN` / `cmMix` / `engramAdd` / `earlyMaybe` / `matVecI8` /
  `hadamardMix`，`begin()` 补附属缓冲空检查，早退默认关闭。修掉 `kv_proj`
  输出为 `2*K*D` 的头数推导错误（原按 `K*D` 推导会得到双倍 kv_heads）。
  新增 4 条导出测试（MLA+MoE+PFC+Engram+Early / Hadamard / CM / memory 拒绝），
  测试 47 passed。C 端无编译器，未做二进制对拍。
- 2026-11-21：P11 C 后端补齐附属物 —— Memory（B1 静态槽 + B2 动态环形槽，
  `memoryRecall`）与 Neuromod（`neuromodApply` + `setNeuromod`，ACh 维用余弦新奇度）；
  内核升级 1.3.0。Memory 的静态槽按 PyTorch `view(H,S,hd)` 重解释内存
  （`(h*S+s)*hd+j`），动态槽用 `m*D+h*hd+j`。MSM 导出显式拒绝并给出每层/总内存估算。
  导出测试改为 memory/neuromod 正向 + MSM 拒绝，共 48 passed。
- 2026-11-21：P7 收尾 —— README 增加真机 CPU 基准（7.2M 标准 133.9 tok/s、
  silent-dash 随机草稿 66.6 tok/s、85.3M MoE 41.6 tok/s），版本已为 `0.1.0`；
  测试 48 passed。P0–P11 全部完成。
- 下一步：可选 —— `allowed_ids` 在服务请求体暴露、Kernifer 调试台展示、
  C 端二进制对拍（需先有 g++/clang 或 ESP32 工具链）。
- 2026-11-21：**M1 统一推理契约 + Llama 通用路径**（详见
  `.trae/documents/CloumiInfer-主流模型支持与HLM推理加速.md`）—— 新增
  `model_base.py`（`CausalLM` Protocol / `has_native_prefill` / `prefill_logits`）
  与 `llama.py`（LlamaConfig / RMSNorm / RoPE(linear+llama3) / GQA / SwiGLU /
  分块 prefill / tie / `to_half`）。`Session` 支持 batch，`prefill` 走统一入口，
  采样新增 `distribution_batch` / `logits_to_tokens`。测试 55 passed。
- 2026-11-21：**M2 权重格式** —— `hf_loader.py`（HF 名映射 + safetensors 分片 +
  `pytorch_model.bin` 回退 + `tokenizer.json` → `HFBPEVocab`）、`gguf.py`
  （v2/v3 解析 + F32/F16/BF16/F64/I8/I16/I32/I64 + Q4_0/Q8_0/Q4_K 反量化）、
  `onnx_weights.py`（initializer 作权重源）；`registry.load_model` 自动探测
  HF 目录 / `.gguf` / `.onnx`，CLI 增加 `--arch {auto,helix,llama,gguf,onnx}`。
  新增测试 21 条（合成 GGUF 逐字节校验反量化），全量 76 passed。
- 2026-11-21：**M3 AetherFlow 图后端** —— `aether/graph_llama.py`（整段 prefill
  图 + 单 token step 图，按 `(batch,seq,kv_len)` 分桶）、`aether/graph_helix.py`
  （Helix 主骨干 S=1 step 图：SSM 递推 + 窗口注意力 + GQA + split-half RoPE +
  slice/concat 左移 cache）、`aether/model.py`（`AetherCausalLM` 满足 `CausalLM`
  契约；Helix prefill 逐 token）、`aether/__init__.py`（仓库同级路径注入 +
  `available()`）。`tests/test_aether_parity.py` 11 条：Llama/Helix 六种配置
  逐步 diff ≤ 6e-8，含引擎端到端与显式拒绝用例。CLI 新增
  `--backend {torch,aether,auto}`。CUDA：`tests/test_aether_cuda.py`（无设备
  skip）与 `scripts/verify_aetherflow_cuda.py`（真机 `fallback=False` 校验，
  Llama/Helix 对拍 + 最大误差）。全量 87 passed, 3 skipped。
- 2026-11-21：**M4 KV 分页 + 连续批处理** —— `kv_cache.py`（`PagedKVCache`：
  块表 allocate/free/append/gather/block_table，int8 对称量化 + `set_scales`，
  暂作为独立存储层，**未接入 attention**，torch 路径仍用连续 KV）；
  `scheduler.py`（`ContinuousBatcher`：动态 add/cancel、超 `max_seq` 显式抢占、
  每条序列独立 `torch.Generator`；批内左侧 pad 有效 KV、右侧追加新 token，
  `cache["mask"]` 屏蔽 padding、`cache["pos"]` 给出批内各自位置，step 后取尾部
  `n+1` 个 KV 拆回，无需搬运）。`engine.generate_batch` + `last_batch_stats`；
  `GenerationResult.finish_reason`（stop/length/preempted/cancelled）；
  服务端 `BatchRunner`（窗口聚合 + Future）与 `--batch-mode/--max-batch/--max-seq`；
  服务请求体透传 `allowed_ids`。
  三个坑（已修，勿重犯）：
  1) `cache["pos"]` 为 `[B]` 时必须先 `view(-1,1)` 再喂 RoPE；否则 S==1 时
     1D 被当成 `[L]`，query 广播成 `[B,H,B,hd]`，SDPA 直接报形状不符。
  2) 批内 step 后拆回 KV 的切片起点是 `grown - n - 1`（含新 token），
     少减 1 会丢一个 KV 且 `len` 与实际长度不一致，越解越偏。
  3) 单条 standard 路径原来吃了**两个 SOS**（`_stream` 拼一次、`engine.prefill`
     再加一次），与 silent-dash/early-rise 不一致；`_standard_tokens` 改为直接
     `prefill_logits`，这是 generate 与 generate_batch 能逐位对齐的前提。
  Helix 因 SSM 状态带标量 `pos` 无法批内对齐，靠
  `supports_batched_decode` 自动串行（`stats["serial"]=True`），不做静默降级。
  新增 `tests/test_scheduler.py` 5 条（批/单一致、动态增删取消无泄漏、抢占、
  分页跨块读写、块耗尽抛错）。全量 92 passed, 3 skipped。
- 2026-11-21：**M5 低比特量化** —— `lowbit.py`：`Int8WeightLinear`
  （int8 `[out,in]` + f32 `[out]` scale）、`Int4WeightLinear`（uint8 打包
  `[out,ceil(in/2)]`，低 4 位在前、值=nibble-8，与 `quantize.py` 同一套编码）、
  `from_float` / `quantize_model` / `dequantize_model` / `quantized_modules`。
  默认跳过 `tok_emb/out_head/lm_head/ln_final/norm`（词表两端敏感，且
  tie_word_embeddings 时 out_head 与 tok_emb 共享 Parameter，量化会互相污染）。
  只省权重常驻内存与读带宽，**不省算力**（forward 里反量化后走普通 F.linear）。
  - AetherFlow：`flat_weights(model, quant=)` 对 INT8 喂 `.q`(i8 `[in,out]`) +
    `.scale`([out])，`graph_llama.build_llama_graph(quant="int8")` 改走
    `linear_i8`；INT4 由宿主侧反量化成 f32 后仍走 matmul（图结构不变）。
    Helix 图遇到低比特权重显式 `NotImplementedError`（不做静默降级）。
  - CLI：`--quant {none,int8,int4,fp16}`（chat/generate/bench；serve 未加）。
    `fp16` 走 `LlamaLM.to_half`（仅 CUDA）。量化后 aether 后端会读到 i8 权重，
    与 torch 反量化路径逐位对齐（`test_aether_int8_matches_torch`）。
  - `engine.bench` 新增 `weight_bytes/weight_mib/peak_mem_mb/peak_mem_scope`；
    CPU 无统一分配器统计，峰值用 `tracemalloc`（**只覆盖 Python 侧分配**，
    数值偏小，必须看 scope 再横向比较），CUDA 用
    `torch.cuda.max_memory_allocated()`。
  - 新增 `tests/test_lowbit.py` 8 条（int8/int4 误差界、奇数 in_features
    补齐、skip 词表两端、Llama 端到端 <5e-2、反量化还原、fp16 [CUDA skip]、
    aether int8 对拍）。全量 100 passed, 4 skipped。
- 2026-11-21：**M6 HLM 推理优化（只省开销，不改数学）** ——
  - `HelixBlock.step`：`memory/msm` 未启用时不再 `+0`（`acc = y_global+y_local`
    后按需累加）；末尾 `out.add_(res)` 原地加残差，省一次 `[B,embed]` 分配。
    `out` 必须是本步新建张量（乘法/门控结果），不能对输入别名原地加。
  - `compile_support.py`：`maybe_compile(fn, mode="reduce-overhead")`，
    **`CLOUMI_COMPILE=1` 才启用**，拿不到 `torch.compile` 或包装失败时
    `warnings.warn` 回退 eager。`InferenceEngine.__init__` 生成 `_step_fn`，
    `Session.step` 优先用它（`step_fn=None` 时等价 `model.step`）。
    torch.compile 是惰性的，真正编译错误可能在首次调用才抛，此开关只保证
    「脚手架失败可回退」。**实测（Windows CPU 无 C++ 编译器）**：inductor
    首次调用抛 `InvalidCxxCompiler`，因此 `maybe_compile` 里额外打开
    `torch._dynamo.config.suppress_errors = True`，让首次调用自动回退 eager
    （只打印 dynamo 警告），推理不再直接崩掉。
  - `ssm_fused.has_cuda_fastpath()` / `window_attn_fused.has_cuda_fastpath()`：
    只探测 `torch.cuda.is_available()` + `csrc/*.hip` 是否存在，**不触发 JIT**，
    首次结果缓存。CUDA 上不可用时 HelixSSM 回退分块 scan、窗口注意力回退
    unfold 版（数学等价）；CPU 的 `ssm_fused.cpp` 路径保持不变。
  - 坑：`HelixBlock.step` 一直无条件计算 SSM 与窗口通路（不读 `use_ssm/
    use_window` 开关），因此 `use_ssm=False` 时 step 与 forward 本就不一致；
    不要拿这种配置做「step==forward」对拍，属既有语义而非本次优化引入。
  - 新增 `tests/test_optimizations.py` 5 条（默认/`use_memory` 下 step 与
    forward 一致、compile 抛错回退 + warning、默认不编译、bench 冒烟）。
    全量 105 passed, 4 skipped。
- 2026-11-21：**M7 发布收尾（0.2.0）** ——
  - `pyproject.toml`：版本 `0.1.0` → `0.2.0`；新增 optional deps
    `hf`（safetensors）、`gguf`（空，纯 Python 解析）、`onnx`（onnx>=1.15）、
    `aetherflow`（aetherflow>=0.1）。
  - README 重写四节：「支持的模型与权重格式」（Helix `.pt` / 自描述目录、
    Llama HF 目录 / GGUF Q4_0·Q4_K·Q8_0 / ONNX 权重源）、「执行后端与量化」
    矩阵（torch / AetherFlow / C，及 int8/int4/fp16 的适用边界）、「性能基准」
    （bench 内存口径 + `CLOUMI_COMPILE` / 连续批处理 / HLM 步进优化）、
    安装 extras 与测试计数（109 项：105 通过、4 跳过）。
  - 本里程碑只改文档与包元数据，不动推理代码；M1–M7 每个里程碑单独提交。
- 2026-11-21：**性能实测（Windows CPU，py3.8 / torch 2.4.1+cpu / 4 threads，无 CUDA）**
  —— 均为单进程实测值，跨进程有 ±10% 波动，只用于量级比较。
  - Helix 真实模型 `models/nucleus_helix_zh_base.pt`（6.3M 参数 / 24.05 MiB）：
    - 纯 `model.step` 循环：6.4–7.6 ms/tok（131–162 tok/s）；
    - 引擎 `generate_batch`：约 140 tok/s（32 token 输出）。与裸 step 的差值主要来自
      prompt 的 prefill token 也耗时但只计 completion（约 35 次前向产出 32 token，
      效率 91%）以及每 token 的采样/切片 Python 开销 —— **文本解码不是瓶颈**，
      见下方微基准实测；
    - prefill（逐 token 喂）4/32/128 token 均约 145 tok/s —— 当时 Helix 没有并行
      prefill，`prefill` 只是 step 的循环封装（并行 prefill 已随后落地，见文末记录）；
    - 量化：fp32 24.05 MiB → int8 11.68 MiB（-51%）/ 90.2 tok/s；
      int4 9.61 MiB（-60%）/ 42.4 tok/s（`replaced=56, skipped=['out_head']`）。
      CPU 上反量化开销大于带宽收益，**int8 已是当前 CPU 的最优点，int4 不建议**；
    - 连续批处理：`stats={'serial': True, 'max_batch_seen': 1}`，4 条并发
      143.4 tok/s ≈ 单条 140.6 tok/s，**Helix 走 serial 路径，批处理不提速**。
  - Llama tiny（4 层 / hidden 256 / 16.01 MiB，随机权重）：
    - torch fp32 decode 2.74–3.13 ms/tok（320–365 tok/s）；
      prefill 32/128/256 = 6.1k/10.8k/12.1k tok/s；
    - int8 4.76 MiB → 191 tok/s；int4 2.88 MiB → 94 tok/s（同 Helix 结论）；
    - AetherFlow fp32 91.8 tok/s、int8 51.1 tok/s，prefill 比 torch 慢 2.7–4x：
      **小模型下图构建/调度开销占主导**，图后端适合大模型或 CUDA；
    - 连续批处理（每条 32 token）：1/4/8 条 = 286.1/705.5/1081.7 tok/s
      （8 条约 3.8x，`max_batch_seen` = 1/4/8，`serial=False`）。
  - `CLOUMI_COMPILE=1`：本机无 C++ 编译器，inductor 首次调用失败后靠
    `suppress_errors` 回退 eager，330.4 tok/s（与 eager 同量级，无收益）。
  - M5(`9a28888`) vs M6(`8f583de`) 同模型交替测 4 轮：M6 中位 7.003/6.886
    ms/tok，M5 中位 6.943/6.804 ms/tok —— **差异在噪声内（CPU 收益 <1%）**；
    M6 的原地化主要省分配，对 CPU 小 batch 不是瓶颈。
  - Qwen3-0.6B 权重加载失败：HF loader 严格拒绝 Qwen3 独有的
    `self_attn.q_norm/k_norm`，属当前支持边界（仅 Llama 架构）。
- 2026-11-21：**流式解码改增量 `IncrementalDecoder`**（`tokenizer.py`，
  engine `_stream` 与 scheduler `_emit` 共用）——原实现每个 token 都
  `decode(gen)` 全量再差分，是 O(n²)。纯文本微基准（真实中文词表）：
  32/128/512/1024 token = 全量 0.1/2.0/19.1/54.7 ms，增量 0.0/0.3/0.6/1.2 ms。
  CPU Helix（6.5 ms/token）下这些毫秒被模型耗时淹没，**A/B 差异在噪声内**；
  但快模型 / GPU（0.1–0.3 ms/token）与长输出（≥512 token）下是数量级改善。
  字节级词表（ByteVocab / HFBPEVocab）按 UTF-8 边界保留残尾字节，跨 token
  的多字节字符不会出 `�`；等价性由 `test_incremental_decoder_matches_full_decode`
  与 `test_stream_text_matches_non_stream` 覆盖（107 passed, 4 skipped）。
- 2026-11-21：**Helix 并行 prefill**（`helix.py`）—— `HelixLM.prefill(ids, caches)`
  一次前向算完整段：SSM 走分块 scan、窗口注意力按 `pos0` 偏移做 RoPE 并拼上
  cache 里最近 W-1 个历史 K/V，结束后把 SSM 终态与最近 W 个窗口 KV 写回 caches，
  因此**后续 step 与纯逐 token 路径等价**（容差级）。
  - 正确性关键点（勿改动）：
    1) `_ssm_chunked_scan` 的 pad 步必须把 `dt` 置 0，否则导出的 `h_T` 多衰减
       pad 次；`return_state=True` 返回块间递推的最终状态 `h_cur`；
    2) 窗口带状 mask 必须用**绝对位置** `pos0 + t-(W-1)+d >= 0`，分块续算时
       cache 槽位与 RoPE 都按绝对位置对齐（`_window_attn(pos0=, past_k=, past_v=)`）；
    3) 分块 prefill 需要 `_ssm_chunked_scan(..., h0=)` 与 `HelixSSM.forward(h0=)`
       从缓存状态续算；`fused`/`ckpt` 分支在 `h0`/`return_state` 时跳过。
  - 自动回退：`_can_parallel_prefill()` 为假（engram / 全局 neuromod / memory /
    msm / moe / delta / frozen_state / 关闭 SSM 或窗口）时退回逐 token step，
    语义不变；`model_base.prefill_logits` 无需改动即可受益。
  - 实测（`nucleus_helix_zh_base.pt`，CPU 4 threads）：逐 token vs 并行
    32 = 200→13 ms（15.2x）/ 128 = 690→20 ms（34.6x）/ 512 = 2945→43 ms（67.8x），
    max|Δlogit| ≤ 1.5e-6。引擎端到端（生成 32 token，5 轮取最小）：
    prompt 2/12/32/96/256 token = 0.99x / 1.29x / 1.77x / 3.13x / 6.86x，
    输出文本逐位相同（短 prompt 无回归，收益随 prompt 线性增长）。
  - 新增 `tests/test_optimizations.py` 4 条：prefill 与 step 的 logits/cache 对拍、
    prefill 后继续 step、跨块分块 prefill（总长 > window）、有状态模块回退。
    全量 111 passed, 4 skipped。
- 2026-11-21（后续四项，均已提交）：
  1) **分页 KV 接入推理路径**：`PagedCacheList` 把 `PagedKVCache` 包装成模型
     cache，每步按 block_table gather 成 `[B,H,L,hd]`；模型在 `paged=True` 的
     cache 上只上报本次新增 KV（`new_k/new_v`），由调度器 `flush` 落池，KV 不再
     保留连续副本。`PagedKVCache.append_many` 一次写多层；**`[H,T,hd]` 必须
     permute 而非 reshape**（S>1 时 reshape 会按内存序错位，这是本轮踩过的坑）。
     分页池按 rid 分配，无法批内拼装 → 自动强制串行；`generate_batch(paged=True)`。
     实测与连续 KV 逐位一致（max|Δ|=0）。
  2) **Qwen3 / Mistral 支持**：`LlamaConfig.qk_norm`（RoPE 前 per-head RMSNorm，
     hf_loader 按 `self_attn.q_norm/k_norm` 是否存在自动开启）与
     `sliding_window`（mask 加下界 `pos-W+1`）。AetherFlow 图后端对这两项显式
     拒绝（请用 torch 后端）。实测 Qwen3-0.6B fp32：prefill/step/full 一致
     （2.5e-5），端到端 7.7 tok/s，中文输出正常。
  3) **图后端附属结构**：`hadamard / route_gate / rwkv_cm` 现已支持，用蝶形
     reshape+加减实现 Walsh-Hadamard；对拍误差 ≤1.1e-7。其余附属结构仍拒绝。
  4) **验证脚本**：`scripts/verify_aetherflow_cuda.py` 增加 `--cpu-only`
     （ReferenceBackend 图 vs 裸 torch 模型自检）与 `--structures`
     （baseline/hadamard/route_gate/rwkv_cm）。本机 `--cpu-only` 全 PASS。
- 当前剩余（**本机不可验证**）：
  - CUDA 真机跑 `python scripts/verify_aetherflow_cuda.py`（脚本已就绪）；
  - `CLOUMI_COMPILE=1` 基准需带 inductor 的环境；
  - Helix 的 `memory / msm / moe / pfc / neuromod / engram / shared_layers /
    delta / frozen_state` 在图后端仍显式拒绝。
- 本轮四项的实测（Windows CPU，4 threads，prefill/decode 均用 `best-of-2/3`）：
  | 模型 / 场景 | 结果 |
  |---|---|
  | Helix base prefill 32 | 逐 token 179 tok/s → 并行 2876 tok/s（**16.1x**） |
  | Helix base prefill 128 | 179 → 6851 tok/s（**38.2x**） |
  | Helix base decode | 172.6 tok/s（6 ms/step） |
  | Qwen3-0.6B prefill 32 | 9.6 → 116.9 tok/s（**12.2x**） |
  | Qwen3-0.6B prefill 128 | 9.6 → 172.7 tok/s（**18.0x**） |
  | Qwen3-0.6B decode | 9.72 tok/s（103 ms/step）；分页 KV 9.59（**-1.3%**） |
  | Qwen3-0.6B 批 decode | batch 1/2/4 = 10.7 / 14.4 / 21.4 tok/s |
  | Qwen3-0.6B INT8 | 421 MiB（float 1680 MiB），decode 4.25 tok/s（**-56%**） |
  结论：分页 KV 的 gather 本身很便宜（0.6B 上仅 -1.3%），端到端
  `generate_batch(paged=True)` 相对连续批处理约慢 1.5x，原因是分页池按 rid
  分配、**无法批内拼装而强制串行**，不是 gather 的开销；INT8 在 CPU 上
  反量化成本远大于省下的读带宽，只适合内存受限场景。
- 2026-11-21（结构化输出 + 确定性采样，对标 DeepInfer）：
  1) **结构化约束** `structured.py`：规格 → 字节级自动机（regex/EBNF 用 Thompson
     NFA，JSON Schema 用不可变帧栈下推机）→ 词表 trie 每步 DFS 出可行 token。
     自动机必须工作在**字节**层（BPE token 可能只是 UTF-8 字符的一部分）；
     `.` 按一个完整 UTF-8 字符编译，字符类按单字节解释。
  2) 三个必须记住的实现点：
     - `_NFA.step` 合并转移集必须用 `set.update`，`|=` 对 tuple 会报错；
     - JSON 容器成员的值要用 `_value_schema(f)`（对象看 `child` 帧、数组看
       `items`），**不能用容器自身 schema**；
     - 数组 frame 的初始 stage 统一为 `"value"`，空数组靠
       `b==']' and kind=="arr" and count==0` 关闭；否则首元素不进 `_scalar_done`。
  3) 掩码顺序：`ban_leading_punct` 之后再做结构化 mask，且启用结构化时**跳过**
     标点屏蔽（否则首字符 `{` 被误禁）；EOS 只在自动机接受态给 0 分。
     非法 token 被强制喂入时构造直接进入 `invalid`，之后只放行 EOS。
  4) 性能：`_JsonMachine.cache_key` 把字符串 buf 折叠成「长度类别」，
     `try_skip` 对字符串内容整段快进；`_TokenTrie` 用 cache_key 缓存 allowed 集，
     首次进入某状态要扫全词表（15 万词表约 1 秒），后续命中。`MAX_EXPAND=1.5M`
     防病态规格卡死。
  5) **确定性采样**：`SamplingConfig.seq_seed + deterministic=True`，
     每步随机源 = `(seq_seed*6364136223846793005 + step*1442695040888963407) % (2^63-1)`，
     只依赖 (种子, 步数)，与批内其它序列/批大小/重采次数无关。开启后全局
     `seed` 不再播种，外部 `torch.Generator` 被忽略。`force_prefix` 不经采样
     但已输出，调度器与引擎都调用 `sampler.prime(prefix)` 推进自动机。
  6) 互斥与限制：约束状态每序列一份，`distribution_batch` 有约束时抛错（调度器
     逐序列采样、共享前向不受影响）；结构化与 `silent-dash`/`early-rise` 互斥，
     配置后告警降级为 standard；JSON Schema 只支持 `type enum const properties
     required additionalProperties items minItems maxItems minLength maxLength`，
     `anyOf/oneOf/$ref/pattern` 抛 `NotImplementedError`；EBNF 不支持递归规则。
  7) 接入面：`SamplingConfig.structured`；CLI `--regex/--json-schema/--json-object/
     --grammar/--seq-seed/--deterministic`；OpenAI 服务识别 `response_format`
     （`json_object` / `json_schema.json_schema.schema`）与原生 `structured`。
- 当前测试基线：**145 passed, 4 skipped**（共 149 项）。

### Helix（SSM）连续批处理：固定状态拼批

- 事实校正：Helix 没有增长型 KV。`create_cache` 只有 `ssm [B,D,N]`、
  窗口 `k/v [B,H,W,hd]`、`pos`、`mem_k/v [B,M,D]`、`mem_w/mem_n`，大小与序列长度无关；
  Nucleus 侧与 C 内核也是同一套固定状态。分页 KV / KV 卸载 / PagedAttention 只对
  Llama 系成立，不要套到 SSM 上。
- 批内位置：`pos` 从 int 改为 `[B]` long 张量（`create_cache` 建立）；
  `_window_attn_step` 的 RoPE 用 `[B,1,half]`、窗口 mask 用 `[B,W]`；
  `memory.step` 的 stride 写入改为按行 `nonzero` 索引；`mem_w/mem_n` 同样是 `[B]`；
  pfc 慢状态计数改成 `[B,1]` 均值，批内步数可以不同。
- 兼容：`Block.forward`（分块 prefill）要求批内位置一致，不一致显式抛
  `ValueError`，避免静默算错 mask。
- scheduler：新增 `_batched_step_ssm`，只沿 batch 维 cat 固定状态
  （`ssm/k/v/mem_k/mem_v/pfc_sum/pfc_n/prev_x`），`pos/mem_w/mem_n` 拼成 `[B]`；
  `mod` 等模型级状态整批共享。engram（`hist`）与 MSM（`pend`）无法按行对齐，
  检测到就回退逐条 step，结果正确、仅少一次合批。
- 模型声明：`HelixLM.supports_batched_decode = True`、`batched_decode_kind = "ssm"`，
  scheduler 据此分流；Llama 分支（KV 左 pad + mask + 步后裁剪）完全不动。
- 验证：`test_helix_batched_step_matches_per_sequence`（不同 prompt 长度、含动态记忆，
  合批 logits 与逐条一致 1e-5）、`test_helix_batch_matches_single_sequence`
  （三条不同长度 prompt 端到端逐 token 一致，`max_batch_seen == 3`、`serial=False`）。
- 下一步：多 worker / 网关按前缀 hash 路由（快照可跨机传，但本进程内先做单机 LRU）。
- 吞吐实测（CPU，6 层 / embed=256 / expand=2 / d_state=16 / window=64，4 条不同长度
  prompt、32 token 贪心，取 2 次最快）：
  `batch=1 42.1 tok/s`、`batch=2 42.7 tok/s（1.01x）`、`batch=4 69.2 tok/s（1.64x）`，
  三组输出逐 token 一致。batch=2 没有收益说明该尺寸下瓶颈是逐步 Python/框架开销，
  合批要把 batch 拉大到 4 才能摊薄；大模型或 GPU 上收益会更早出现。

### SSM 状态快照前缀缓存

- 对象差异：Transformer 复用按 token 增长的 KV block；SSM 缓存的是「处理完某段
  前缀后的整份 `create_cache` 快照 + 末位 logits」。快照大小与前缀长度无关（MB 级），
  所以不需要块表/引用计数，直接整份 clone。
- 索引：`cloumi_infer/prefix_cache.py` 的 `SSMStateCache`，key 为滚动 crc32
  （第 i 项对应 `tokens[:i+1]`），`lookup` 从最长前缀往回找，O(L)；命中前用完整
  token 序列校验 hash 冲突；LRU 淘汰，`min_tokens=8` 以下不存，`max_tokens` 上限
  防止把超长 prompt 的整份状态常驻。
- 命中路径：最长命中长度 `n` 的 `pos = n`；`n == len(tokens)` 直接返回快照 logits，
  否则只对 `tokens[n:]` 继续 `prefill_logits`，然后把新整段写回缓存（长 prompt
  由此逐步建立更长前缀）。快照被 `step` 原地改写，命中后必须 `clone_cache`。
- 接入面：`InferenceEngine(prefix_cache_size=N)`（`0` 关闭，默认 16 项）；
  engine 的 `_prefill_session` 同时服务 `prefill()` 与 standard 生成路径；
  `ContinuousBatcher(prefix_cache=...)` 在 `_prefill` 命中，统计写
  `stats["prefix_hits"] / stats["prefix_tokens_saved"]`。缓存挂在 engine 上，
  `generate_batch` 每次新建 batcher 也能跨请求复用。
- 限制（显式）：只对 `batched_decode_kind == "ssm"` 生效；静态 KV / CUDA Graph /
  分页 KV 不走（状态在模型内部或按块分配）；`min_tokens` 以下短 prompt 不缓存。
- 验证：`test_prefix_cache_second_request_hits`、`_extends_shared_prefix`、
  `_clone_isolation`、`_lru_and_min_tokens`、`_across_generate_batch`、
  `_disabled_for_llama`；全量 **145 passed, 4 skipped**。
- 实测（CPU，Helix 6 层 / embed=256 / expand=2 / d_state=16 / window=64 /
  `use_memory=True`，921 token 前缀）：
  | 场景 | 冷 | 命中 |
  | --- | --- | --- |
  | 整段相同 prompt prefill | 10658 ms | 1.4 ms（约 7500x） |
  | 921 token 前缀 + 15 token 扩展 | 10496 ms | 167 ms（62.8x） |
  | generate TTFT（同 prompt） | 11291 ms | 1.7 ms |
  快照 3.34 MB / 条（大小只与模型宽度/层数有关，与前缀长度无关）。CPU 上单 token
  递推约 11 ms，所以扩展段仍按 token 数线性计费，收益只在「省掉的前缀」上。
- 服务侧：`serve --prefix-cache N`（默认 16，`0` 关闭），`/healthz` 每个模型的
  `prefix_cache` 字段直接返回命中/节省 token/条目数；CLI `chat/generate`
  用 `--prefix-cache N`（默认 0，不改变单请求内存占用）。
- 下一步：多 worker / 网关按前缀 hash 路由（快照可跨机传，单机先做进程内 LRU）。

### 同机多副本 + 前缀哈希路由

- 新增 `cloumi_infer/router.py`：`ReplicaPool(engines, route_tokens=64)`，接口与
  `InferenceEngine` 对齐（`generate / generate_batch / encode / decode /
  last_batch_stats / prefix_cache.stats()`），`ModelEntry.engine` 直接换成 pool。
- 路由：只 hash prompt 的前 `route_tokens` 个 token（crc32 → 副本下标），同一前缀
  恒等同一副本，前缀不同自然摊开；不做额外负载均衡，避免破坏快照亲和。
- 副本共享权重（只读推理、`model.eval()`），所以同设备 N 副本**不增加算力**；
  收益是前缀缓存分区、批处理队列隔离、以及将来多机网关的同构路由语义。
  多设备时用 `build_replicas(model, ..., devices=["cuda:0", "cuda:1"])`，
  非首设备走 `deepcopy(model).to(dev)`。
- `generate_batch` 按副本分组后逐组调用对应 engine，再按原下标拼回；
  `last_batch_stats` 聚合（groups / max_batch_seen / prefix_hits / preempted）。
- 服务：`serve --replicas N --route-tokens K`（默认 1 / 64），`/healthz` 的
  `replicas` 与 `prefix_cache`（各副本求和）直接可读。
- 限制（显式）：组间当前串行执行（CPU 上避免 torch 线程超订），跨设备并行需要
  按设备分线程后再评估；不同 cache 类型的副本会直接报错，不做隐式降级。
- 验证：`tests/test_router.py` 5 项（亲和/分布、共享权重输出一致、批处理分组
  与顺序、统计聚合、类型不一致报错）；全量 **150 passed, 4 skipped**。

### 服务指标与按模型配额

- 动机：多副本/批处理/前缀缓存都落地后，服务缺「可观测」与「可隔离」——出问题
  只能看日志，多模型共用进程时一个模型能把全局闸门吃满。
- `cloumi_infer/metrics.py`：进程内线程安全计数，按模型分桶（不用 prometheus_client，
  单进程服务零依赖，`GET /metrics` 直接吐 JSON 供采集）。
  - 计数：`requests_total / rejected_queue / rejected_quota / errors_total /
    generations / streams / queue_waits`；
  - 累加量：`queue_wait_ms / ttft_ms / latency_ms / tokens_out_total /
    tokens_prompt_total`，快照里额外给均值与 `tokens_per_s`。
  - 语义：`requests_total` 在通过参数校验后计数（含随后 429）；`queue_wait_ms`
    是「拿到闸门位 → 真正开始前向」的串行锁等待，能直接看出排队恶化。
- 埋点位置：`_generate_sync`（非流式串行）、`_stream_worker`（流式，含客户端
  断开后仍记一次）、批处理分支（submit 前记排队、future 完成后记生成），异常路径
  统一 `errors_total += 1`；`_release(entry)` 保证闸门位与配额**成对**释放。
- 配额：`Quota` 每模型一把独立 `BoundedSemaphore`，`serve --model-quota NAME=N`
  （可重复，`0`/未配置 = 不限）。获取顺序是「先配额、后全局闸门」，配额失败不会
  占闸门位；429 按原因分别计入 `rejected_quota` / `rejected_queue`。
- `/metrics` 输出：`uptime_s`、按模型的指标 + `replicas / quota / prefix_cache /
  last_batch_stats`、`gate.quotas`、`batch.stats`、全局 `totals`；`/healthz` 的
  模型条目也补了 `quota` 字段。
- 验证：`tests/test_metrics.py` 6 项（初始零值/非流式计数/流式计数/排队 429 归因/
  配额隔离且不泄漏闸门位/跨模型 totals 聚合）；全量 **156 passed, 4 skipped**（160 项）。
- 限制（显式）：指标是进程内的，多进程/多机部署需要各自抓取后再聚合；无直方图，
  P99 需在采集侧按时间序列估算。
- 下一步：多进程 / 多机网关（ReplicaPool 的路由语义可直接上提到网关层）。

## WSL + AMD 显卡实测（2026-11-21）

目标：在 Windows 主机（torch 2.4.1+cpu、无 HIP SDK）之外，用 WSL2 的 DXG 直通
把 AMD Radeon RX 7650 GRE（RDNA4 / gfx1100）跑起来。

**环境事实**
- WSL2 Ubuntu 22.04，内核 `6.18.33.2-microsoft-standard-WSL2`，
  `/dev/dxg`（`crw-rw-rw-`）存在；**没有 `/dev/kfd`**（WSL 走 DXG，不是原生 ROCm）。
- 系统 ROCm **7.2.53211**：`/opt/rocm/bin/rocminfo` 能识别
  `gfx1100` / `amdgcn-amd-amdhsa--gfx1100` / Marketing Name `AMD Radeon RX 7650 GRE`；
  `/opt/rocm/lib/librocdxg.so.1`、`libhsa-runtime64.so.1.18.70204`（含 `/dev/dxg` 字符串）。
- Python 3.10.12，pip 22.0.2（装大 wheel 必须 `--no-cache-dir`，否则报
  `ValueError: Memoryview is too large`）。

**torch 的坑（重要）**
- 装 `torch==2.9.1+rocm6.4`（`--index-url .../whl/rocm6.4`）能装成功，但
  `torch.cuda.is_available()` **恒为 False**：
  - wheel 自带 `torch/lib/libhsa-runtime64.so`（SONAME `libhsa-runtime64.so.1`）
    **不含** `/dev/dxg`，且与系统 7.2 的 HSA runtime 同名；进程里先加载者胜出，
    所以 torch 的 6.4 runtime 看不到 DXG 设备。
  - 结论：**6.4 wheel 在 WSL/DXG 上不可用**，不是权限/驱动问题（root 直接跑也一样）。
- 另：同一进程里 `import torch`（6.4）之后再构造 AetherFlow 的 hip 后端会
  `hipInit 失败 code=100`，原因同上（hsa-runtime SONAME 冲突）。
  要用 AetherFlow HIP，进程里**不要 import torch**。
- 修复方向：装 `torch==2.10.0+rocm7.0`（`.../whl/rocm7.0`，ROCm 7.0 的 HSA
  runtime 应与系统 7.2 一样带 DXG 检测）。验证命令：
  `wsl -e bash -lc "python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())'"`

**AetherFlow `hip` 后端：已在本机跑通（不依赖 torch/cupy）**
```bash
# 必须显式给 HIP_PATH 与 LD_LIBRARY_PATH，并且进程内不要 import torch
HIP_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH python3 ...
```
- 构造：`af.get_backend("hip", fallback=False)` → `HipBackend`；
  `device_info` 为 `DeviceInfo(name='AMD Radeon RX 7650 GRE', total_memory_bytes=8.5GB)`。
  注意 `aetherflow` 是源码目录，`sys.path` 要加的是
  `/mnt/g/Cloumi/aetherflow`（内层包），只加 `/mnt/g/Cloumi` 会拿到空 namespace 包。
- 数值：8×16 @ 16×32 f32，max|err| = **1.9e-6**。
- 算力：4096³ f32 = **52.7 ms / 2.61 TFLOPS**；同机 WSL numpy CPU
  （485 ms / 283 GFLOPS）→ **9.2x**。
- m=1 GEMV（1024×3072）：`execute` 3.78 ms；`capture` 成 hipGraph 后
  `plan.run` **1.93 ms（2.0x）**。瓶颈不是算力，而是每次把权重
  host→device 拷贝。`plan.mutable_inputs` / `plan.memory_bytes` 是**属性**不是方法；
  `b.capture(g, sample_inputs=feed)` → `plan.run(feed)`。
- 推论：图后端要真正跑 0.6B decode，需要让权重常驻显存（capture 时只把
  token id 作为可变输入），否则每 token 都要重传权重，收益会被吃掉。

**torch 2.10.0+rocm7.0：可用，但必须 `LD_PRELOAD` 系统 HSA**
- wheel 自带 `torch/lib/libhsa-runtime64.so` **仍不含** `/dev/dxg`（和 6.4 一样），
  但 SONAME 与系统 7.2 相同（`libhsa-runtime64.so.1`），所以预加载系统版本即可顶替：
  ```bash
  LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1 python3 ...
  ```
- 验证结果：`2.10.0+rocm7.0`、`torch.version.hip=7.0.51831`、
  `torch.cuda.is_available()=True`、设备 `AMD Radeon RX 7650 GRE`、**7.9 GiB**。
- 两条路径的互斥关系：torch 路径要 `LD_PRELOAD`；AetherFlow `hip` 路径不要
  `import torch`、也不用 `LD_PRELOAD`（它按 `HIP_PATH`/`LD_LIBRARY_PATH` 找 7.2）。
- 安装踩坑：`pip install torch==2.10.0+rocm7.0` 必须先 `--no-cache-dir`；
  6.4 与 7.0 版本号不同，`--force-reinstall` 不必需；装完 `triton-rocm 3.6.0` 会随附。

**Qwen3-0.6B 实测（GPU = WSL2 / RX 7650 GRE / fp32 + warm）**

| 场景 | Windows CPU（4 threads） | WSL GPU | 加速 |
|---|---:|---:|---:|
| prefill 32（并行） | 116.9 tok/s | **853.8 tok/s** | 7.3x |
| prefill 128（并行） | 172.7 tok/s | **2442.7 tok/s** | 14.1x |
| prefill 128（逐 token） | 9.6 tok/s | 33.4 tok/s | 3.5x |
| decode 单条（端到端） | 9.72 tok/s | **19.2–22.3 tok/s** | 2.0–2.3x |
| decode batch4 | 21.4 tok/s | **60.2 tok/s** | 2.8x |
| decode batch8 | — | **70.3 tok/s**（fp16 80.2） | — |

- 纯 kernel：fp16 4096³ matmul **7.4 TFLOP/s**（首次 4.1，需预热）。
- fp32 峰值显存 2.26 GiB；fp16 单条不涨反降（16.6 tok/s），batch8 才 +14%。
- **decode 的瓶颈是 kernel launch 而不是带宽**：32 token / 1437 ms ≈ 45 ms/token，
  28 层 × 每层约 7 个小 kernel，WSL 上每次启动约 0.1–0.2 ms。batch 越大越摊薄
  （1→4→8：22.3→60.2→70.3 tok/s）。
- **分页 KV 在 GPU 上更吃亏**：batch4 从 60.2 降到 17.0 tok/s（-72%），
  每步 gather + 强制串行把 kernel 数放大；CPU 上只慢 1.5x。GPU 场景默认用连续 KV。
- `generate_batch` 的 `last_batch_stats` 在 GPU 上确认 `serial=False, max_batch_seen=8`，
  即真批处理生效。

**两个常见加速手段在 ROCm/WSL 上的实测（Qwen3-0.6B，fp32，warm）**

1. `torch.compile`（`compile_support.maybe_compile`）
   - `CLOUMI_COMPILE=1` 走的 `mode="reduce-overhead"` **直接崩溃**：
     CUDA Graph 会复用静态输出缓冲，而 `llama.py` 的 KV cache 是
     `k = torch.cat([prev_k, k], dim=2)` 每步增长的张量，第二次 run 就报
     `accessing tensor output of CUDAGraphs that has been overwritten`。
     ROCm 的 hipGraph 复现同样语义，不是 torch 版本问题；除非把 KV 改成
     预分配定长 + 原地写入（会牵动整条 decode 路径），否则该模式不可用。
   - 绕开 CUDA Graph、手动 `torch.compile(model.step, mode="default", dynamic=True)`：
     首次编译 **91.8 s**，之后单条 **34.6 tok/s**（同脚本 eager 约 26.5），
     约 +30%；但编译等待对交互式服务不可接受，且 `dynamic=True` 下形状变化仍会重编译。
     结论：**不作为默认**，保留开关即可。
2. `torch.set_float32_matmul_precision("high")`（ROCm 上等价于允许 TF32 类降精度）
   - single **28.1 → 28.5 tok/s（+1.4%）**，batch4 **70.2 → 70.8 tok/s（+0.9%）**，
     输出文本完全一致。
   - 收益几乎为零，印证前面的判断：decode 是 kernel-launch bound，不是算力 bound，
     降精度只影响 matmul 的计算时间，不影响 28 层 × 约 7 个小 kernel 的排队开销。
     因此**不做全局设置**，也不写进 `InferenceEngine`。

3. 静态 KV + 手工 CUDA Graph（`CLOUMI_STATIC_KV` / `CLOUMI_GRAPH`，已落地）
   - 为什么 `torch.compile(reduce-overhead)` 不行：即使 KV 改成预分配定长，
     `pos_t.add_()` 与 `index_copy_` 仍然是「对图输入的原地写入」，inductor 报
     `skipping cudagraphs due to mutated inputs (57 instances)` 并静默退化成普通
     compiled 函数。把缓存挂到模型属性上也无效——dynamo 会把 dict 里的张量
     lift 成 graph input。
   - 采用手动 `torch.cuda.CUDAGraph()` 捕获 `model.step_static`：图输入只剩
     1 个 token 张量，KV 与 pos 都是被捕获的模块内部状态，每步
     `tok.fill_ → replay`。
   - 三个实现要点（缺一不可）：
     a. KV 预分配 `[1, hkv, cap, hd]`，用 `index_copy_(2, idx, k)` 原地写；
     b. 位置不能是 Python int（会被固化进图），必须用 0 维张量 `pos_t`，
        且各层共享同一对象，只在 `_run` 末尾 `add_(S)` 一次；
     c. 容量校验必须留在引擎侧（图内不能有依赖张量值的分支）。
   - 捕获细节：先 side stream 预热 3 次，保存 `pos`，捕获后再 `pos.fill_(saved)`；
     捕获本身会真的执行一次 step，不回退位置会白跳一个 token。
   - 端到端（Qwen3-0.6B，cap=64，32 token，含采样）：
     fp32 动态 KV 22.8 → fp32 静态+图 30.1 → fp16 静态+图 45.5 tok/s，
     输出逐 token 一致。纯 replay 还要再快约 20%。
   - 容量扫描（replay-only）：cap 64/128/256 逐步变慢（attention 计算量随 cap 线性
     增长），建议按 `prompt + max_tokens` 取整到 64 的倍数；fp16 收益来自权重读带宽
     减半，是单条 decode 最大的杠杆。
   - 局限：仅单序列、仅 Llama 架构；图与静态 cache 绑定，多请求靠复用同一份
     cache（`enable_static_cache` 形状相同就复用并归零位置）——服务端已有全局锁，
     并发安全由那把锁保证。

