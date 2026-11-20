"""Nucleus 底层张量计算层（可逐步升级）。

这是框架里唯一直接接触底层计算库的模块。上层（nn / model / train）
一律从这里导入，不直接依赖具体计算库。

当前后端：PyTorch（第一步，最简单、可 GPU 训练）

升级路径（逐步替换本模块内部实现，上层代码不变）：
    PyTorch  ->  NumPy / 纯 Python（自研 CPU 算子）
             ->  C / CUDA / 专用内核（边缘部署 + 极致性能）
"""
import os
import sys

# AMD ROCm on WSL2 需要这些 HSA 环境变量才能在 import torch 时检测到 GPU。
# 仅在 ROCm 环境（存在 /opt/rocm，或用户已配置 ROCM_HOME / HSA_OVERRIDE_GFX_VERSION）
# 时设置，避免在 NVIDIA / CPU 环境下产生无意义的 HSA 变量噪声。
_is_rocm = (
    os.path.isdir("/opt/rocm")
    or "ROCM_HOME" in os.environ
    or "HSA_OVERRIDE_GFX_VERSION" in os.environ
)
if _is_rocm:
    # 让 HSA runtime 走 /dev/dxg 检测 GPU（否则 torch 看不到 A 卡）
    os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
    # gfx1102（RX 7600/7650 GRE）在 torch wheel 里无预编译 kernel，伪装成 gfx1100 复用
    # RDNA3 kernel。默认仅兜底 gfx1102；其它 GPU（如 gfx1030）请 export CLOUMI_ROCM_GFX=10.3.0。
    _gfx = os.environ.get("CLOUMI_ROCM_GFX", "11.0.0")
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", _gfx)

# 未激活 venv 时（直接 /path/to/venv/bin/python 运行），venv/bin 不在 PATH 上，
# 会导致 torch cpp_extension 的 JIT 编译（ssm_fused）找不到 ninja。把当前 Python
# 所在目录前置到 PATH，保证 venv 内与 torch 同装一处的 ninja 等工具可被 subprocess 找到。
_venv_bin = os.path.dirname(os.path.abspath(sys.executable))
if _venv_bin and _venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

Tensor = torch.Tensor

# 后端标识（用于日志）
backend_name = "torch"


def select_device(prefer_gpu: bool = True) -> torch.device:
    """选择训练设备：优先 GPU（若可用），否则 CPU。"""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# QAT（训练即量化）：让模型在训练时就适应低比特量化噪声，
# 避免小模型训完再后量化导致的崩坏（Needle / Cactus Quants 思路）。
# 采用直通估计（STE）：forward 用量化值，backward 梯度直通原值。
# ============================================================

def fake_quantize(x, nbits=8):
    """对称逐张量伪量化（STE）。forward 返回量化值，backward 梯度直通。"""
    qmin = -(2 ** (nbits - 1))
    qmax = 2 ** (nbits - 1) - 1
    scale = x.detach().abs().max().clamp(min=1e-8) / qmax
    q = (x / scale).round().clamp(qmin, qmax)
    xq = q * scale
    return x + (xq - x).detach()


class QLinear(nn.Module):
    """带权重伪量化的 Linear（QAT）。"""

    def __init__(self, in_features, out_features, bias=True, nbits=8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.nbits = nbits
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            bound = 1 / (self.in_features ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        w = fake_quantize(self.weight, self.nbits)
        return F.linear(x, w, self.bias)


class QEmbedding(nn.Module):
    """带权重伪量化的 Embedding（QAT）。"""

    def __init__(self, num_embeddings, embedding_dim, nbits=8):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.nbits = nbits
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight, std=1.0)

    def forward(self, x):
        w = fake_quantize(self.weight, self.nbits)
        return F.embedding(x, w)


def enable_qat(model, nbits=8):
    """原地把模型中的 Linear / Embedding 替换为 QAT 版本（保持 state_dict 键不变）。"""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear) and not isinstance(child, QLinear):
            dev, dt = child.weight.device, child.weight.dtype
            new = QLinear(child.in_features, child.out_features,
                          child.bias is not None, nbits).to(dev, dt)
            new.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                new.bias.data.copy_(child.bias.data)
            setattr(model, name, new)
        elif isinstance(child, nn.Embedding) and not isinstance(child, QEmbedding):
            dev, dt = child.weight.device, child.weight.dtype
            new = QEmbedding(child.num_embeddings, child.embedding_dim, nbits).to(dev, dt)
            new.weight.data.copy_(child.weight.data)
            setattr(model, name, new)
        else:
            enable_qat(child, nbits)
        # 裸 nn.Parameter 权重（MoE 专家 / Engram 查表 / Hadamard 对角）也随 QAT 量化：
        # 这些模块带 qat_bits 属性（初始 None），forward 里据此对权重做伪量化。
        if hasattr(child, "qat_bits"):
            child.qat_bits = nbits
    return model


__all__ = ["torch", "nn", "F", "optim", "Tensor", "backend_name", "select_device",
           "fake_quantize", "QLinear", "QEmbedding", "enable_qat"]
