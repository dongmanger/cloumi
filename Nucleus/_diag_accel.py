"""测量 train 模式下加速度的 latent 贡献，判断动作条件改善空间。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_c3.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.train()  # train 模式：BatchNorm 用 batch stats（与训练一致）

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
B = 128
loss_fn = torch.nn.MSELoss()

o_list, a_list, on_list = [], [], []
for _ in range(B):
    o, a, on = gen_trajectory(env, T)
    o_list.append(o); a_list.append(a); on_list.append(on)
o_hist = torch.stack(o_list)        # [B,T,C,H,W]
a_hist = torch.stack(a_list)
o_next = torch.stack(on_list)

z_hist = model.encode_seq(o_hist)   # [B,T,D]
z_next = model.encode(o_next)       # [B,D]
z_target = torch.cat([z_hist[:, 1:], z_next.unsqueeze(1)], dim=1)

# 惯性外推：z_hat[t] = z_hist[t] + (z_hist[t]-z_hist[t-1])（一阶差分估计速度）
z_prev = torch.cat([z_hist[:, :1], z_hist[:, :-1]], dim=1)  # t=0 退化为位置不变
z_inertial = 2 * z_hist - z_prev

mse_pos = loss_fn(z_hist, z_target).item()
mse_inertial = loss_fn(z_inertial, z_target).item()
print("=" * 60)
print(f"「位置不变」MSE(z_hist, z_target)        = {mse_pos:.4f}")
print(f"「惯性外推」MSE(z_inertial, z_target)    = {mse_inertial:.4f}")
print(f"→ 惯性外推相对位置不变改善 = {mse_pos/mse_inertial:.2f}×")
print("=" * 60)
print(f"惯性外推残差（≈加速度+噪声的 latent 贡献）MSE = {mse_inertial:.4f}")
print(f"若此值显著（>0.1），说明动作条件有实质改善空间，模型没学到是另有原因；")
print(f"若此值极小（<0.01），说明加速度在 latent 空间贡献被 BatchNorm 压缩，改善空间本就不大。")
