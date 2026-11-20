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
│       ├── helix_inference.h# 新版内核（1.1.0，源自 Cloumi-Text-Helix 部署副本）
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

## 6. 阶段计划

- [x] P0 骨架：git 仓库、pyproject、目录、`ModelConfig`
- [x] P1 Python 内核：复制模型定义 + `engine.py`（cache 契约）+ `sampling.py`
- [x] P2 对拍：全量 vs 增量逐 token 一致；对 Nucleus 原实现逐 token 一致
- [x] P3 CLI：`chat / generate / bench`
- [x] P4 服务：OpenAI 兼容 + SSE + Web 调试台 + 并发语义
- [x] P5 权重：`.pt` 加载 + `convert` 自描述格式
- [x] P6 C 后端：新版内核入库 + 导出 + deploy 校验
- [ ] P7 文档与发布：README、benchmark 数据、`0.1.0`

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
- 下一步：P7 完稿 README、版本 `0.1.0` 发布提交。
