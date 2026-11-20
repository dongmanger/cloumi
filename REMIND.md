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

## 4. 目标目录结构

```
CloumiInfer/
├── cloumi_infer/
│   ├── backend.py           # 只含 torch 后端抽象
│   ├── config.py            # ModelConfig（含开关集与签名）
│   ├── tokenizer.py         # ByteVocab / BPE
│   ├── sampling.py          # 单一采样实现（min-p / greedy / rep / 首标点 / min_gen）
│   ├── engine.py            # InferenceEngine：prefill / step / generate / stream
│   ├── registry.py          # 模型发现与加载（.pt / 自描述目录）
│   ├── convert.py           # .pt <-> 自描述目录
│   ├── model/               # helix.py / msm.py / neuromod.py / fused 算子
│   ├── server/              # FastAPI（OpenAI 兼容 + SSE）+ static/index.html
│   ├── export/              # 量化 + C header 导出
│   ├── backend_c/           # helix_inference.h + deploy
│   ├── rag/                 # knowledge base + grounding（可选）
│   └── cli.py               # chat / generate / bench / serve / convert / export-c
├── tests/
├── REMIND.md
└── pyproject.toml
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

## 6. 阶段计划

- [ ] P0 骨架：git 仓库、pyproject、目录、`ModelConfig`
- [ ] P1 Python 内核：复制模型定义 + `engine.py`（cache 契约）+ `sampling.py`
- [ ] P2 对拍：全量 vs 增量逐 token 一致；对 Nucleus 原实现逐 token 一致
- [ ] P3 CLI：`chat / generate / bench`
- [ ] P4 服务：OpenAI 兼容 + SSE + Web 调试台 + 并发语义
- [ ] P5 权重：`.pt` 加载 + `convert` 自描述格式
- [ ] P6 C 后端：新版内核入库 + 导出 + deploy 校验
- [ ] P7 文档与发布：README、benchmark 数据、`0.1.0`

## 7. 对拍门槛（验收标准）

- 同一 ckpt、同一 prompt、`temperature=0` 时，新框架 `generate` 输出与
  `Nucleus/train.py:generate_incremental` **逐 token 完全一致**；
- 增量解码 vs 全量前向：logits max|Δ| < 1e-4（fp32 CPU）；
- C 内核：与 Python argmax 一致率 100%（沿用 golden 用例）。

## 8. 运行环境

```powershell
# Windows（仅 CPU 推理/服务）
python -m pip install -e .[server]
python -m cloumi_infer.cli chat --ckpt run/model.pt
```

## 9. 进度记录

- 2026-11-20：完成需求对齐，创建独立仓库与交接文档。
