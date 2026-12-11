"""验证方案 C 的加性外推（act_shift）是否多余：动作条件是否其实靠 Δ/B/C 注入。"""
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

# 手动构造「无加性外推」的预测：直接走 predictor(z_hist, act_emb)，跳过 z+act_shift
def predict_noshift(model, z_hist, act_emb):
    out = model.predictor(z_hist, act_emb)
    B_, T_, D = out.shape
    return model.pred_proj(out.reshape(B_ * T_, D)).reshape(B_, T_, D)

B_ = 128
o_all, a_all, nxt_all = [], [], []
for _ in range(B_):
    oh, ah, on = gen_trajectory(env, T)
    o_all.append(oh); a_all.append(ah); nxt_all.append(on)
o_hist = torch.stack(o_all); a_hist = torch.stack(a_all); o_next = torch.stack(nxt_all)

with torch.no_grad():
    z_hist = model.encode_seq(o_hist)
    act_emb = model.action_encoder(a_hist)
    z_full = model.encode_seq(torch.cat([o_hist, o_next.unsqueeze(1)], dim=1))
    z_target = z_full[:, 1:]

    # 完整方案 C（z + act_shift → predictor）
    z_hat_full = model.predict(z_hist, a_hist)
    # 无加性外推（只有 Δ/B/C 注入）
    z_hat_noshift = predict_noshift(model, z_hist, act_emb)
    # 零动作（完整路径）
    z_hat_zero = model.predict(z_hist, torch.zeros_like(a_hist))

    print("=" * 60)
    print(f"MSE(完整方案C 真实)   = {loss_fn(z_hat_full, z_target).item():.4f}")
    print(f"MSE(无加性外推 真实)   = {loss_fn(z_hat_noshift, z_target).item():.4f}")
    print(f"MSE(完整方案C 零动作)  = {loss_fn(z_hat_zero, z_target).item():.4f}")
    print(f"MSE(位置不变)          = {loss_fn(z_hist, z_target).item():.4f}")
