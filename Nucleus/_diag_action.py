"""诊断动作条件为何没被学到：检查 AdaLN 权重生长 + 动作敏感度。"""
import torch

from nucleus.world import NucleusWorld
from nucleus.world.synth import PointMass2D, gen_trajectory

ckpt = torch.load("world_dynamics.pt", map_location="cpu")
model = NucleusWorld(img_size=ckpt["img_size"], patch_size=ckpt["patch_size"],
                     embed=ckpt["embed"], depth=ckpt["depth"],
                     d_state=ckpt["d_state"], action_dim=ckpt["action_dim"],
                     pred_depth=ckpt["pred_depth"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

print("=" * 60)
print("1) AdaLN 权重范数（零初始化起步，应已从 0 长起来）")
for i, layer in enumerate(model.predictor.layers):
    w = layer.adaLN[-1].weight
    b = layer.adaLN[-1].bias
    print(f"   layer{i}  weight.norm={w.norm().item():.4f}  bias.norm={b.norm().item():.4f}")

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
    print(f"   |z_hist| 尺度          = {z_hist.norm().item():.4f}")
    print(f"   |predict(a)-predict(0)| = {(out_a - out_zero).norm().item():.4f}")
    print(f"   |predict(a)-predict(r)| = {(out_a - out_rand).norm().item():.4f}")

print("=" * 60)
print("3) 动作 embedding 尺度 vs latent 尺度")
act_emb = model.action_encoder(a_hist.unsqueeze(0))
print(f"   |act_emb| = {act_emb.norm().item():.4f}   |z_hist| = {z_hist.norm().item():.4f}")

print("=" * 60)
print("4) 位置→latent 敏感度（动作位移 2px vs 噪声 0.2px 的 latent 区分度）")
s = torch.tensor([16.0, 16.0])
with torch.no_grad():
    zs = model.encode(env.render(s).unsqueeze(0))
    zdx = model.encode(env.render(s + torch.tensor([2.0, 0.0])).unsqueeze(0))
    zdy = model.encode(env.render(s + torch.tensor([0.0, 2.0])).unsqueeze(0))
    zn = model.encode(env.render(s + torch.tensor([0.2, 0.0])).unsqueeze(0))
    print(f"   |encode(s+2px)-encode(s)|   = {(zs - zdx).norm().item():.4f}")
    print(f"   |encode(s+2px,y)-encode(s)| = {(zs - zdy).norm().item():.4f}")
    print(f"   |encode(s+0.2px)-encode(s)| = {(zs - zn).norm().item():.4f}")
    print(f"   |encode(s)| = {zs.norm().item():.4f}")
    print(f"   → 区分度 = 2px位移latent差 / 0.2px噪声latent差 = "
          f"{(zs - zdx).norm().item() / (zs - zn).norm().item():.2f}×")
