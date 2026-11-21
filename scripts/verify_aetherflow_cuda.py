"""在带 CUDA 的机器上验证 AetherFlow CUDA 后端与参考后端数值一致。

用法（在 CloumiInfer 根目录）：

    python scripts/verify_aetherflow_cuda.py                 # 真机：CUDA vs 参考实现
    python scripts/verify_aetherflow_cuda.py --cpu-only      # 无 GPU：图 vs torch 模型
    python scripts/verify_aetherflow_cuda.py --structures hadamard,route_gate

脚本自检：

1. 环境探测：torch 是否看得到 CUDA、cupy 是否安装、aetherflow 是否可导入、
   已注册后端有哪些；
2. 构造 ``CudaBackend``（``fallback=False``，失败直接报原因，不静默退回 CPU）；
3. 用小 Llama 与 Helix（含 hadamard / route_gate / rwkv_cm 附属结构）各跑
   4 步增量解码，与参考实现逐位比较 logits 与每层 cache，打印最大绝对误差。

``--cpu-only`` 不依赖 GPU：用 ``ReferenceBackend`` 跑同一张图，再与裸 torch
模型的 step 对拍，用来在没有显卡的机器上验证「图构建 + 脚本本身」是否正常。

退出码 0 表示全部通过；1 表示环境或数值校验失败。
"""

from __future__ import annotations

import argparse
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
# CPU 上用 numpy 参考图 vs torch 模型，误差应更小
_ATOL_CPU = 1e-4

# Helix 附属结构组合（图后端已覆盖的三种纯线性模块）
_HELIX_CASES = {
    "baseline": {},
    "hadamard": {"use_hadamard": True},
    "route_gate": {"use_route_gate": True},
    "rwkv_cm": {"use_rwkv_cm": True},
}


def _probe(af, backend_name: str = "cuda") -> bool:
    print("=" * 62)
    print("环境探测")
    print("=" * 62)
    print("python            :", sys.version.split()[0])
    print("torch             :", torch.__version__)
    print("torch.cuda 可用   :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("设备              :", torch.cuda.get_device_name(0))
        print("torch.version.cuda:", torch.version.cuda, " hip:", torch.version.hip)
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
    if backend_name == "hip":
        # HIP 后端走 ctypes 直连 amdhip64/hiprtc/hipblas，不需要 torch.cuda/cupy
        print("HIP 后端依赖      : amdhip64.dll / hiprtc / hipBLAS（AMD HIP SDK）")
        print("HIP_PATH          :", os.environ.get("HIP_PATH") or "（未设置）")
    print()
    if backend_name == "hip":
        return True        # 是否能构造交给 get_backend 报具体原因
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


def _helix(**kw):
    torch.manual_seed(0)
    args = dict(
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
    args.update(kw)
    model = HelixLM(**args)
    model.eval()
    return model


def _torch_rollout(model, tokens):
    """裸 torch 模型逐 token 解码，作为 --cpu-only 的参考实现。"""
    caches = model.create_cache(batch=1)
    logits = []
    with torch.no_grad():
        for tok in tokens:
            logits.append(model.step(torch.tensor([tok]), caches).numpy())
    return np.stack(logits), caches


def _rollout(wrapper, backend, tokens):
    wrapper._backend = backend
    caches = wrapper.create_cache(batch=1)
    logits = []
    for tok in tokens:
        out = wrapper.step(torch.tensor([tok], dtype=torch.long), caches)
        logits.append(out.detach().numpy())
    return np.stack(logits), caches


def _verify_one(af, backend, title, wrapper, tokens, torch_model=None, atol=_ATOL):
    print("-" * 62)
    print(title)
    print("-" * 62)
    if torch_model is None:
        ref_logits, ref_caches = _rollout(wrapper, af.ReferenceBackend(), tokens)
    else:
        ref_logits, ref_caches = _torch_rollout(torch_model, tokens)
    got_logits, got_caches = _rollout(wrapper, backend, tokens)

    err = float(np.max(np.abs(got_logits - ref_logits)))
    print("logits 最大绝对误差: %.3e" % err)
    ok = err <= atol
    if not ok:
        print("  [FAIL] logits 超出容差 %.1e" % atol)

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
            if diff > atol:
                print("  [FAIL] layer %d cache %s 误差 %.3e" % (i, key, diff))
                ok = False
    print("结果: %s" % ("PASS" if ok else "FAIL"))
    print()
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="验证 AetherFlow 图后端数值一致性")
    parser.add_argument("--cpu-only", action="store_true",
                        help="无 GPU：用 ReferenceBackend vs torch 模型自检")
    parser.add_argument("--backend", default="cuda", choices=("cuda", "hip"),
                        help="硬件后端：cuda（NVIDIA）或 hip（AMD ROCm/HIP SDK）")
    parser.add_argument("--structures", default="all",
                        help="Helix 附属结构，逗号分隔：all / baseline / "
                             "hadamard / route_gate / rwkv_cm")
    args = parser.parse_args(argv)

    try:
        af = import_af()
    except ImportError as exc:
        print("[error] %s" % exc)
        return 1

    if args.structures == "all":
        cases = dict(_HELIX_CASES)
    else:
        names = [n.strip() for n in args.structures.split(",") if n.strip()]
        unknown = [n for n in names if n not in _HELIX_CASES]
        if unknown:
            print("[error] 未知结构: %s（可选: %s）"
                  % ("、".join(unknown), "、".join(_HELIX_CASES)))
            return 1
        cases = {n: _HELIX_CASES[n] for n in names}

    tokens = [3, 7, 11, 5]
    ok = True

    if args.cpu_only:
        print("=" * 62)
        print("CPU 自检：ReferenceBackend 图 vs 裸 torch 模型")
        print("=" * 62)
        print()
        llama = _llama()
        ok &= _verify_one(af, af.ReferenceBackend(), "Llama 图 vs torch",
                          AetherCausalLM(llama), tokens,
                          torch_model=llama, atol=_ATOL_CPU)
        for name, kw in cases.items():
            model = _helix(**kw)
            ok &= _verify_one(af, af.ReferenceBackend(), "Helix[%s] 图 vs torch" % name,
                              AetherCausalLM(model), tokens,
                              torch_model=model, atol=_ATOL_CPU)
        print("=" * 62)
        print("总体结果:", "PASS" if ok else "FAIL")
        print("=" * 62)
        return 0 if ok else 1

    backend_name = args.backend
    if not _probe(af, backend_name):
        if backend_name == "cuda":
            print("[error] torch 看不到 CUDA 设备：请检查驱动与 CUDA 版 torch")
        else:
            print("[error] HIP 环境不可用：请安装 AMD HIP SDK 并设置 HIP_PATH")
        return 1

    try:
        hw_backend = af.get_backend(backend_name, fallback=False)
    except Exception as exc:
        print("[error] %s 后端构造失败：%r" % (backend_name.upper(), exc))
        if backend_name == "cuda":
            print("        请确认已安装 cupy（与 CUDA 版本匹配）且设备可用。")
        else:
            print("        请确认 AMD HIP SDK 已安装（amdhip64 / hiprtc / hipBLAS），"
                  "且 GPU 架构在支持列表内。")
        return 1

    print("%s 后端已就绪：name=%r" % (backend_name.upper(), hw_backend.name))
    print()

    try:
        ok &= _verify_one(af, hw_backend, "Llama 增量解码对拍",
                          AetherCausalLM(_llama()), tokens)
        for name, kw in cases.items():
            ok &= _verify_one(af, hw_backend, "Helix[%s] 增量解码对拍" % name,
                              AetherCausalLM(_helix(**kw)), tokens)
    except af.BackendCapabilityError as exc:
        print("[FAIL] %s 后端能力面不覆盖该图：%s" % (backend_name.upper(), exc))
        return 1

    print("=" * 62)
    print("总体结果:", "PASS" if ok else "FAIL")
    print("=" * 62)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
