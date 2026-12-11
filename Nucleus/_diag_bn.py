"""诊断 BatchNorm1d 的 train/eval 不一致是否抹掉了 encode 的位置敏感度。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_c4.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]

# 打印 projector / pred_proj 里 BatchNorm 的 running stats 量级
print("=" * 60)
for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.BatchNorm1d):
        rm = mod.running_mean.norm().item()
        rv = mod.running_var.mean().item()
        print(f"BatchNorm[{name}]: |running_mean|={rm:.3f}  mean(running_var)={rv:.4f}")

# 生成一批轨迹（B 条），同一批分别在 train / eval 模式 encode
B_ = 64
o_all, a_all, nxt_all = [], [], []
for _ in range(B_):
    oh, ah, on = gen_trajectory(env, T)
    o_all.append(oh)
    a_all.append(ah)
    nxt_all.append(on)
o_hist = torch.stack(o_all)          # [B, T, 3, H, W]
a_hist = torch.stack(a_all)
o_next = torch.stack(nxt_all)

loss_fn = torch.nn.MSELoss()

def measure(mode):
    model.train(mode == "train")
    with torch.no_grad():
        z_hist, z_target, z_true = model(o_hist, a_hist, o_next)
        _, _, z_zero = model(o_hist, torch.zeros_like(a_hist), o_next)
        z_prev = torch.cat([z_hist[:, :1], z_hist[:, :-1]], dim=1)
        z_inertial = 2 * z_hist - z_prev
    # z_hist 相邻帧差异（encode 对位置/帧的敏感度）
    adj = loss_fn(z_hist[:, 1:], z_hist[:, :-1]).item()
    std = z_hist.std().item()
    print(f"[{mode}] z_hist相邻帧MSE={adj:.4f}  z_hist全局std={std:.4f}")
    print(f"[{mode}] 位置不变MSE={loss_fn(z_hist, z_target).item():.4f}  "
          f"匀速外推MSE={loss_fn(z_inertial, z_target).item():.4f}  "
          f"真实MSE={loss_fn(z_true, z_target).item():.4f}  "
          f"零动作MSE={loss_fn(z_zero, z_target).item():.4f}")

print("=" * 60)
measure("train")
measure("eval")
