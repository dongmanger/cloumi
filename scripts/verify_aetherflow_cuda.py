"""在带 CUDA 的机器上验证 AetherFlow CUDA 后端与参考后端数值一致。

用法（在 CloumiInfer 根目录）：

    python scripts/verify_aetherflow_cuda.py

脚本自检三件事：

1. 环境探测：torch 是否看得到 CUDA、cupy 是否安装、aetherflow 是否可导入、
   已注册后端有哪些；
2. 构造 ``CudaBackend``（``fallback=False``，失败直接报原因，不静默退回 CPU）；
3. 用小 Llama 与 Helix 各跑 4 步增量解码，与 ``ReferenceBackend`` 逐位比较
   logits 与每层 cache，打印最大绝对误差。

退出码 0 表示全部通过；1 表示环境或数值校验失败。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from cloumi_infer.aether import import_af
from cloumi_infer.aether.model import AetherCausalLM
from cloumi_infer.helix import HelixLM
from cloumi_infer.llama import LlamaConfig, LlamaLM

# GPU 与 numpy 参考实现不是同一套指令，4 步递推内 5e-3 足够严格。
_ATOL = 5e-3
_RTOL = 5e-3


def _probe(af) -> bool:
    print("=" * 62)
    print("环境探测")
    print("=" * 62)
    print("python            :", sys.version.split()[0])
    print("torch             :", torch.__version__)
    print("torch.cuda 可用   :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("设备              :", torch.cuda.get_device_name(0))
    print("aetherflow 路径   :", getattr(af, "__file__", "?"))
    try:
        names = af.registered_backends()
    except Exception as exc:
        print("已注册后端        : 读取失败 %r" % (exc,))
        names = ()
    print("已注册后端        :", "、".join(names) or "（无）")
    try:
        import cupy  # noqa: F401

        print("cupy              : 已安装")
    except Exception:
        print("cupy              : 未安装（CUDA 后端需要它）")
    print()
    return bool(torch.cuda.is_available())


def _llama():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        intermediate_size=32,
        max_position=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = LlamaLM(cfg)
    model.eval()
    return model


def _helix():
    torch.manual_seed(0)
    model = HelixLM(
        vocab_size=32,
        embed=16,
        num_layers=2,
        max_seq=64,
        dropout=0.0,
        d_state=8,
        n_scales=2,
        window=4,
        n_heads=4,
        expand=1,
        qkv_rank=0,
        kv_heads=2,
        use_rope=True,
    )
    model.eval()
    return model


def _rollout(wrapper, backend, tokens):
    wrapper._backend = backend
    caches = wrapper.create_cache(batch=1)
    logits = []
    for tok in tokens:
        out = wrapper.step(torch.tensor([tok], dtype=torch.long), caches)
        logits.append(out.detach().numpy())
    return np.stack(logits), caches


def _verify_one(af, cuda_backend, title, wrapper, tokens):
    print("-" * 62)
    print(title)
    print("-" * 62)
    ref_logits, ref_caches = _rollout(wrapper, af.ReferenceBackend(), tokens)
    got_logits, got_caches = _rollout(wrapper, cuda_backend, tokens)

    err = float(np.max(np.abs(got_logits - ref_logits)))
    print("logits 最大绝对误差: %.3e" % err)
    ok = err <= _ATOL
    if not ok:
        print("  [FAIL] logits 超出容差 %.1e" % _ATOL)

    for i, (want, got) in enumerate(zip(ref_caches, got_caches)):
        for key in want:
            if key == "pos":
                same = int(got[key]) == int(want[key])
                if not same:
                    print("  [FAIL] layer %d pos %r != %r"
                          % (i, got[key], want[key]))
                    ok = False
                continue
            diff = float(np.max(np.abs(np.asarray(got[key]) - np.asarray(want[key]))))
            if diff > _ATOL:
                print("  [FAIL] layer %d cache %s 误差 %.3e" % (i, key, diff))
                ok = False
    print("结果: %s" % ("PASS" if ok else "FAIL"))
    print()
    return ok


def main() -> int:
    try:
        af = import_af()
    except ImportError as exc:
        print("[error] %s" % exc)
        return 1

    if not _probe(af):
        print("[error] torch 看不到 CUDA 设备：请检查驱动与 CUDA 版 torch")
        return 1

    try:
        cuda_backend = af.get_backend("cuda", fallback=False)
    except Exception as exc:
        print("[error] CUDA 后端构造失败：%r" % (exc,))
        print("        请确认已安装 cupy（与 CUDA 版本匹配）且设备可用。")
        return 1

    print("CUDA 后端已就绪：name=%r" % cuda_backend.name)
    print()

    tokens = [3, 7, 11, 5]
    ok = True
    try:
        ok &= _verify_one(af, cuda_backend, "Llama 增量解码对拍",
                          AetherCausalLM(_llama()), tokens)
        ok &= _verify_one(af, cuda_backend, "Helix 增量解码对拍",
                          AetherCausalLM(_helix()), tokens)
    except af.BackendCapabilityError as exc:
        print("[FAIL] CUDA 后端能力面不覆盖该图：%s" % exc)
        return 1

    print("=" * 62)
    print("总体结果:", "PASS" if ok else "FAIL")
    print("=" * 62)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
