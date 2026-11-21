"""weight-only 低比特量化（INT8 / INT4，纯 torch，CPU 可用）。

范围
----
- 只量化 ``nn.Linear`` 的**权重**；激活保持原 dtype，forward 里反量化后走
  普通 ``F.linear``。省的是权重常驻内存与读带宽，**不是算力**（与 aetherflow
  的 ``linear_i8`` 语义一致）。
- ``tok_emb`` / ``out_head`` / norm 默认不量化：词表两端对精度敏感，且
  embedding 在 CPU 上收益很小；可用 ``skip`` 覆盖。
- 打包约定与 ``quantize.py`` 完全一致（INT4：低 4 位在前，值 = nibble - 8），
  因此导出的 C 头文件与 torch 路径的编码可以互相校验。

不做隐式降级
------------
- 非 ``nn.Linear`` 一律跳过并记进统计，不猜;
- ``dequantize_model`` 显式还原成 ``nn.Linear``（f32），用于导出/对拍。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SKIP: Tuple[str, ...] = ("tok_emb", "out_head", "lm_head",
                                 "ln_final", "norm")


def _quantize_int8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[out,in] f32 -> (int8 [out,in], f32 [out])，逐输出通道对称量化。"""
    qmax = 127.0
    max_abs = w.abs().amax(dim=1)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale[:, None]), -qmax, qmax)
    return q.to(torch.int8), scale.to(torch.float32)


def _quantize_int4(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[out,in] f32 -> (uint8 [out,ceil(in/2)], f32 [out])，逐输出通道。"""
    qmax = 7.0
    max_abs = w.abs().amax(dim=1)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale[:, None]), -qmax, qmax) + 8.0
    q = q.to(torch.uint8)
    if q.shape[1] % 2:
        q = torch.cat([q, torch.full((q.shape[0], 1), 8, dtype=torch.uint8,
                                     device=q.device)], dim=1)
    lo = q[:, 0::2]
    hi = q[:, 1::2]
    packed = lo | (hi << 4)
    return packed.contiguous(), scale.to(torch.float32)


def _unpack_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """[out,ceil(in/2)] uint8 -> [out,in] int16（值域 -8..7）。"""
    lo = (packed & 0x0F).to(torch.int16)
    hi = ((packed >> 4) & 0x0F).to(torch.int16)
    q = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], -1)
    return q[:, :in_features] - 8


class _WeightOnlyLinear(nn.Module):
    """共享的骨架上界：bias 与形状；具体反量化由子类实现。"""

    bits = 8

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)

    def dequantized_weight(self) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized_weight().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return "in_features=%d, out_features=%d, bits=%d, bias=%s" % (
            self.in_features, self.out_features, self.bits,
            self.bias is not None)


class Int8WeightLinear(_WeightOnlyLinear):
    """INT8 权重：``weight: int8 [out,in]`` + ``scale: f32 [out]``。"""

    bits = 8

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias)
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.int8),
            requires_grad=False)
        self.register_buffer("scale", torch.ones(out_features))

    def dequantized_weight(self) -> torch.Tensor:
        return self.weight.to(torch.float32) * self.scale.to(
            self.weight.device).float()[:, None]


class Int4WeightLinear(_WeightOnlyLinear):
    """INT4 权重：``weight: uint8 [out,ceil(in/2)]`` + ``scale: f32 [out]``。"""

    bits = 4

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias)
        packed = (in_features + 1) // 2
        self.weight = nn.Parameter(
            torch.zeros(out_features, packed, dtype=torch.uint8),
            requires_grad=False)
        self.register_buffer("scale", torch.ones(out_features))

    def dequantized_weight(self) -> torch.Tensor:
        q = _unpack_int4(self.weight, self.in_features)
        return q.to(torch.float32) * self.scale.to(
            self.weight.device).float()[:, None]


def from_float(linear: nn.Linear, bits: int = 8) -> nn.Module:
    """把 ``nn.Linear`` 换成对应的低比特模块（权重来自当前浮点权重）。"""
    if not isinstance(linear, nn.Linear):
        raise TypeError("from_float 只接受 nn.Linear，得到 %s"
                        % type(linear).__name__)
    w = linear.weight.detach().to(torch.float32)
    bias = None if linear.bias is None else linear.bias.detach()
    cls = Int8WeightLinear if bits == 8 else Int4WeightLinear
    if bits not in (4, 8):
        raise ValueError("bits 只支持 4 / 8，得到 %r" % (bits,))
    q, s = _quantize_int8(w) if bits == 8 else _quantize_int4(w)
    device = linear.weight.device
    m = cls(linear.in_features, linear.out_features, bias is not None)
    m.weight = nn.Parameter(q.to(device), requires_grad=False)
    m.scale = s.to(device)
    if bias is not None:
        m.bias = nn.Parameter(bias.to(device).to(linear.weight.dtype))
    else:
        m.bias = None
    return m


def _should_skip(full_name: str, skip: Iterable[str]) -> bool:
    return any(key in full_name for key in skip)


def _walk_replace(parent: nn.Module, prefix: str, convert, stats: Dict):
    for name, child in list(parent.named_children()):
        full = "%s.%s" % (prefix, name) if prefix else name
        new = convert(full, child)
        if new is not child:
            setattr(parent, name, new)
            continue
        _walk_replace(child, full, convert, stats)


def quantize_model(model: nn.Module, bits: int = 8,
                   skip: Iterable[str] = DEFAULT_SKIP) -> Dict:
    """原地把 ``nn.Linear`` 换成低比特模块，返回统计 dict。

    ``skip`` 命中模块全名即跳过（默认跳过词表两端与 norm）。
    """
    if bits not in (4, 8):
        raise ValueError("bits 只支持 4 / 8，得到 %r" % (bits,))
    skip = tuple(skip)
    stats = {"bits": bits, "replaced": 0, "skipped": [],
             "weight_bytes": 0, "float_bytes": 0}

    def convert(full: str, module: nn.Module):
        if not isinstance(module, nn.Linear):
            return module
        if _should_skip(full, skip):
            stats["skipped"].append(full)
            return module
        stats["float_bytes"] += module.weight.numel() * 4
        new = from_float(module, bits=bits)
        stats["replaced"] += 1
        stats["weight_bytes"] += (
            new.weight.numel() * new.weight.element_size()
            + new.scale.numel() * new.scale.element_size()
            + (0 if new.bias is None
               else new.bias.numel() * new.bias.element_size()))
        return new

    _walk_replace(model, "", convert, stats)
    return stats


def dequantize_model(model: nn.Module) -> nn.Module:
    """原地把低比特模块还原成 f32 ``nn.Linear``（导出 / 对拍用）。"""

    def convert(full: str, module: nn.Module):
        if not isinstance(module, _WeightOnlyLinear):
            return module
        w = module.dequantized_weight().detach().to(torch.float32)
        bias = None if module.bias is None else module.bias.detach().to(
            torch.float32)
        lin = nn.Linear(module.in_features, module.out_features,
                        bias=bias is not None)
        lin.weight = nn.Parameter(w)
        if bias is not None:
            lin.bias = nn.Parameter(bias)
        return lin

    _walk_replace(model, "", convert, {})
    return model


def quantized_modules(model: nn.Module) -> List[str]:
    """返回被量化模块的全名（给日志/后端能力判断用）。"""
    return [name for name, m in model.named_modules()
            if isinstance(m, _WeightOnlyLinear)]
