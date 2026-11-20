# CloumiInfer

Cloumi Helix 模型的独立推理框架（暂定名）：单一采样器、统一 cache 契约、Python/C 双后端。

## 安装

```bash
pip install -e .            # 最小依赖（torch + numpy）
pip install -e .[server]    # 含 OpenAI 兼容服务
```

## 快速开始

```bash
cloumi-infer chat   --ckpt runs/small/model.pt
cloumi-infer serve  --ckpt small=runs/small/model.pt --port 8000
cloumi-infer bench  --ckpt runs/small/model.pt --prompt "你好"
```

> 设计说明、迁移映射与验收标准见 [REMIND.md](REMIND.md)。
