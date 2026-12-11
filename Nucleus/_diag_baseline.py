"""测量「位置不变」基线 MSE，验证动作条件的改善空间假设。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_c.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
loss_fn = torch.nn.MSELoss()

n = 200
base, cond, zero = [], [], []
with torch.no_grad():
    for _ in range(n):
        o_hist, a_hist, o_next = gen_trajectory(env, T)
        o_hist = o_hist.unsqueeze(0)
        a_hist = a_hist.unsqueeze(0)
        o_next = o_next.unsqueeze(0)
        z_hist, z_target, z_hat = model(o_hist, a_hist, o_next)
        # 位置不变基线：预测 = 当前帧 latent（z_hat = z_hist）
        base.append(loss_fn(z_hist, z_target).item())
        cond.append(loss_fn(z_hat, z_target).item())
        _, _, z_zero = model(o_hist, torch.zeros_like(a_hist), o_next)
        zero.append(loss_fn(z_zero, z_target).item())

mb = sum(base) / len(base)
mc = sum(cond) / len(cond)
mz = sum(zero) / len(zero)
print("=" * 60)
print(f"「位置不变」基线 MSE（z_hat=z_hist）= {mb:.4f}")
print(f"真实动作模型 MSE               = {mc:.4f}")
print(f"零动作模型 MSE                 = {mz:.4f}")
print("=" * 60)
print(f"→ 动作改善空间（基线/真实）= {mb/mc:.2f}×")
print(f"→ 若基线本身很小（≈真实），说明随机游走历史惯性已足够，动作增量信息本就微弱；")
print(f"  若基线很大（真实 << 基线），说明动作条件确有改善空间，模型没利用是另有原因。")
