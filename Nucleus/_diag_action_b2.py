"""定位方案 B 动作敏感度在链路上哪里消失。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics_b.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
o_hist, a_hist, o_next = gen_trajectory(env, T)
a0 = torch.zeros_like(a_hist)

with torch.no_grad():
    z_hist = model.encode_seq(o_hist.unsqueeze(0))
    act_emb_a = model.action_encoder(a_hist.unsqueeze(0))
    act_emb_0 = model.action_encoder(a0.unsqueeze(0))

    # 层面 1：单个 SSM 块的 ssm 输出 y 对动作的敏感度
    layer = model.predictor.layers[0]
    h = layer.norm(z_hist)
    xz = layer.in_proj(h)
    hh, zz = xz.chunk(2, dim=-1)
    hh = hh.transpose(1, 2)
    hh = torch.nn.functional.pad(hh, (layer.d_conv - 1, 0))
    hh = layer.conv1d(hh).transpose(1, 2)
    hh = torch.nn.functional.silu(hh)
    y_a = layer.ssm(hh, act_emb_a)
    y_0 = layer.ssm(hh, act_emb_0)
    print(f"1) ssm 输出 y 敏感度      |y(a)-y(0)| = {(y_a - y_0).norm().item():.6f}  "
          f"(|y|={y_a.norm().item():.4f})")

    # 层面 2：predictor 输出（pred_proj 前）对动作的敏感度
    p_a = model.predictor(z_hist, act_emb_a)
    p_0 = model.predictor(z_hist, act_emb_0)
    print(f"2) predictor 输出敏感度   |p(a)-p(0)| = {(p_a - p_0).norm().item():.6f}  "
          f"(|p|={p_a.norm().item():.4f})")

    # 层面 3：predict 最终输出（pred_proj 后）对动作的敏感度
    o_a = model.predict(z_hist, a_hist.unsqueeze(0))
    o_0 = model.predict(z_hist, a0.unsqueeze(0))
    print(f"3) predict 最终输出敏感度 |o(a)-o(0)| = {(o_a - o_0).norm().item():.6f}  "
          f"(|o|={o_a.norm().item():.4f})")
