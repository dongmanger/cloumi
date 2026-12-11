"""诊断方案 C 动作增益小：act_shift 尺度 vs z_hist 尺度，以及加性外推本身是否够。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_c4.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
loss_fn = torch.nn.MSELoss()

B_ = 64
o_all, a_all, nxt_all = [], [], []
for _ in range(B_):
    oh, ah, on = gen_trajectory(env, T)
    o_all.append(oh); a_all.append(ah); nxt_all.append(on)
o_hist = torch.stack(o_all); a_hist = torch.stack(a_all); o_next = torch.stack(nxt_all)

with torch.no_grad():
    z_hist = model.encode_seq(o_hist)
    act_emb = model.action_encoder(a_hist)
    act_shift = model.act_proj(act_emb)
    # 目标 z_target[t] = z_{t+1}（对齐 forward：最后一帧是 o_next 的编码）
    z_full = model.encode_seq(torch.cat([o_hist, o_next.unsqueeze(1)], dim=1))
    z_target = z_full[:, 1:]

    # 尺度对比
    print("=" * 60)
    print(f"z_hist  std = {z_hist.std().item():.4f}")
    print(f"act_emb std = {act_emb.std().item():.4f}")
    print(f"act_shift std = {act_shift.std().item():.4f}")
    print(f"act_shift / z_hist 尺度比 = {act_shift.std().item() / (z_hist.std().item() + 1e-8):.4f}")

    # 加性外推本身（z_hist + act_shift）距离 z_target 有多远？
    z_input = z_hist + act_shift
    print(f"MSE(z_hist + act_shift, z_target) 加性外推直接 = "
          f"{loss_fn(z_input, z_target).item():.4f}")
    print(f"MSE(z_hist, z_target)            位置不变基线 = "
          f"{loss_fn(z_hist, z_target).item():.4f}")

    # 真正的位移 latent（z_target - z_hist 的均值/尺度），看动作需覆盖多大
    delta = z_target - z_hist
    print(f"真实位移 latent delta 的 std = {delta.std().item():.4f}")
    print(f"act_shift 与 delta 的余弦相似度 = "
          f"{torch.nn.functional.cosine_similarity(act_shift.flatten(0,1), delta.flatten(0,1), dim=-1).mean().item():.4f}")
    # act_shift 是否与 delta 相关（理想情况 act_shift 应能表达 delta 的一部分）
    print(f"MSE(act_shift, delta)            = {loss_fn(act_shift, delta).item():.4f}")
    print(f"MSE(0, delta) = delta 能量        = {loss_fn(torch.zeros_like(delta), delta).item():.4f}")
