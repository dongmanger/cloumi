"""诊断方案 B 动作注入为何失效：cond_proj 权重 + 动作敏感度。"""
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

print("=" * 60)
print("1) cond_proj 权重范数（应已从初始化长起来）")
for i, layer in enumerate(model.predictor.layers):
    w = layer.ssm.cond_proj.weight
    print(f"   layer{i}  cond_proj.weight.norm={w.norm().item():.4f}  "
          f"(x_proj.norm={layer.ssm.x_proj.weight.norm().item():.4f})")

print("=" * 60)
print("2) 动作敏感度（固定历史 latent，喂不同动作看预测输出变化）")
env = PointMass2D(size=ckpt["img_size"])
T = ckpt["history"]
o_hist, a_hist, o_next = gen_trajectory(env, T)
with torch.no_grad():
    z_hist = model.encode_seq(o_hist.unsqueeze(0))
    out_a = model.predict(z_hist, a_hist.unsqueeze(0))
    out_zero = model.predict(z_hist, torch.zeros_like(a_hist).unsqueeze(0))
    out_rand = model.predict(z_hist, torch.randn_like(a_hist).unsqueeze(0))
    print(f"   |predict(a)-predict(0)| = {(out_a - out_zero).norm().item():.6f}")
    print(f"   |predict(a)-predict(r)| = {(out_a - out_rand).norm().item():.6f}")

print("=" * 60)
print("3) cond_proj(c) 的实际贡献幅度（进入 ssm 的 Δ/B/C logit 增量）")
act_emb = model.action_encoder(a_hist.unsqueeze(0))
layer0 = model.predictor.layers[0]
with torch.no_grad():
    cond_out = layer0.ssm.cond_proj(act_emb)      # [B, T, 2N+D]
    print(f"   |cond_proj(act_emb)| = {cond_out.norm().item():.4f}")
    # 对比：x 经 norm + in_proj + conv + silu 后的尺度
    h = layer0.norm(z_hist)
    xz = layer0.in_proj(h)
    hh, zz = xz.chunk(2, dim=-1)
    hh = hh.transpose(1, 2)
    hh = torch.nn.functional.pad(hh, (layer0.d_conv - 1, 0))
    hh = layer0.conv1d(hh).transpose(1, 2)
    hh = torch.nn.functional.silu(hh)
    x_out = layer0.ssm.x_proj(hh)
    print(f"   |x_proj(x)|          = {x_out.norm().item():.4f}")
    print(f"   → 动作/输入 贡献比 = {cond_out.norm().item() / x_out.norm().item():.4f}")
