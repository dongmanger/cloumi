"""诊断 SIGReg 梯度方向：std<1 时梯度应「拉大」latent（远离 0），std>1 时应「缩小」。

若 <grad, z> > 0 表示梯度与 z 同号（拉大 std），< 0 表示反号（缩小 std，即推坍缩）。
"""
import torch
from nucleus.world import sigreg

print("诊断 SIGReg 梯度方向（应：std<1 时 <grad,z> > 0，std>1 时 < 0）")
for std in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0]:
    z = torch.randn(256, 32) * std
    z.requires_grad_(True)
    s = sigreg(z, n_proj=256, knots=17)
    s.backward()
    grad_proj = (z.grad * z).mean().item()  # >0 拉大 std，<0 缩小 std
    grad_norm = z.grad.norm().item()
    print(f"std={std:5.2f}  SIGReg={s.item():8.3f}  <grad,z>={grad_proj:+10.6f}  |grad|={grad_norm:.4f}")

# 关键：std=0.2（接近冒烟坍缩时的量级）时，梯度是否拉大？
z = torch.randn(256, 32) * 0.2
z.requires_grad_(True)
s = sigreg(z, n_proj=256, knots=17)
s.backward()
print(f"\nstd=0.2 详细：SIGReg={s.item():.3f}，<grad,z>={(z.grad * z).mean().item():+.6f}")
print(f"  若 <grad,z> 为负 → SIGReg 梯度在推坍缩（方向反了/bug）")
print(f"  若 <grad,z> 为正 → SIGReg 梯度正确，坍缩另有原因")
