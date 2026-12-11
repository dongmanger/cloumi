"""验证 HelixSSM 接入融合算子后 forward/backward 正确（fused vs chunked 对拍）。"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from nucleus.text.helix import HelixSSM

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, T, D, N, S = 4, 32, 64, 16, 2

torch.manual_seed(0)
m_fused = HelixSSM(D, N, S, use_fused=True).to(dev)
m_chunk = HelixSSM(D, N, S, use_fused=False).to(dev)
m_chunk.load_state_dict(m_fused.state_dict())  # 相同参数

x = torch.randn(B, T, D, device=dev, requires_grad=True)

y_f = m_fused(x)
y_c = m_chunk(x)
print("forward max diff:", (y_f - y_c).abs().max().item())

# backward：对 x 和全部参数的梯度对拍
def grads(m, xx):
    yy = m(xx)
    loss = yy.sum()
    return torch.autograd.grad(loss, [xx] + list(m.parameters()), allow_unused=True)

gf = grads(m_fused, x)
gc = grads(m_chunk, x)

names = ["x"] + [n for n, _ in m_fused.named_parameters()]
print("\n梯度对拍（fused vs chunked）：")
for n, f, c in zip(names, gf, gc):
    if f is None and c is None:
        continue
    d = (f - c).abs().max().item()
    rel = d / (c.abs().max().item() + 1e-9)
    print(f"  {n:18s}: max diff {d:.3e}  rel {rel:.3e}")

# 确认梯度有限（非 NaN/inf）
all_finite = all(torch.isfinite(f).all().item() for f in gf if f is not None)
print("\nfused 梯度全有限:", all_finite)
print("device:", dev)
