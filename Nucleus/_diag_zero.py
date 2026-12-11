"""解开谜团：零动作下模型到底预测了什么（是否接近匀速外推还是目标）。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_c3.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
loss_fn = torch.nn.MSELoss()

# 单条轨迹，仔细观察
o_hist, a_hist, o_next = gen_trajectory(env, T)
o_hist = o_hist.unsqueeze(0)
a_hist = a_hist.unsqueeze(0)
o_next = o_next.unsqueeze(0)

with torch.no_grad():
    z_hist, z_target, z_true = model(o_hist, a_hist, o_next)
    _, _, z_zero = model(o_hist, torch.zeros_like(a_hist), o_next)
    _, _, z_rand = model(o_hist, torch.randn_like(a_hist), o_next)

    z_prev = torch.cat([z_hist[:, :1], z_hist[:, :-1]], dim=1)
    z_inertial = 2 * z_hist - z_prev   # 匀速外推

    def mse(a, b):
        return loss_fn(a, b).item()

    print("=" * 60)
    print(f"MSE(z_true, z_target)   真实动作 = {mse(z_true, z_target):.4f}")
    print(f"MSE(z_zero, z_target)   零动作   = {mse(z_zero, z_target):.4f}")
    print(f"MSE(z_rand, z_target)   随机动作 = {mse(z_rand, z_target):.4f}")
    print(f"MSE(z_inertial, z_target) 匀速外推 = {mse(z_inertial, z_target):.4f}")
    print(f"MSE(z_hist, z_target)   位置不变 = {mse(z_hist, z_target):.4f}")
    print("-" * 60)
    print(f"MSE(z_zero, z_inertial) 零动作 vs 匀速外推 = {mse(z_zero, z_inertial):.4f}")
    print(f"MSE(z_zero, z_hist)     零动作 vs 位置不变 = {mse(z_zero, z_hist):.4f}")
    print(f"MSE(z_true, z_zero)     真实 vs 零动作 = {mse(z_true, z_zero):.4f}")

    # 逐位置看 z_target 各位置的误差来源
    print("-" * 60)
    for t in range(T):
        tt = z_target[:, t:t+1]
        print(f"位置{t}: 真实={mse(z_true[:, t:t+1], tt):.4f} "
              f"零={mse(z_zero[:, t:t+1], tt):.4f} "
              f"匀速={mse(z_inertial[:, t:t+1], tt):.4f} "
              f"不变={mse(z_hist[:, t:t+1], tt):.4f}")
