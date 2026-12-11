"""验证多级存储专家管理器（colibri multitiering 借鉴）落地到 MoEFFN。

覆盖三点：
1. 数值一致性：tiered 推理与常驻 GPU 的原 MoEFFN 输出一致（不静默改语义）；
2. 分层驻留：路由热度高的专家进入 VRAM，冷专家进入 Disk；
3. 磁盘按需加载：冷专家从磁盘反序列化后数值不丢。

纯 CPU 逻辑（device="cpu"），不占用正在训练的 GPU，可独立运行。
"""
import tempfile

from nucleus.text import backend as B
from nucleus.text.helix import MoEFFN
from nucleus.text.multitier import ExpertTierStore, TIER_VRAM, TIER_DISK


def main():
    B.torch.manual_seed(0)
    dim, ffn_mult, n_experts, top_k = 64, 4, 8, 2
    moe = MoEFFN(dim, n_experts=n_experts, top_k=top_k, ffn_mult=ffn_mult).eval()
    x = B.torch.randn(2, 5, dim)

    # 1) 参考输出：常驻路径（tier_store=None）
    ref = moe(x)

    # 2) 多级存储：从 MoEFFN 拷贝专家权重，接回同一实例触发 tiered 路径
    disk = tempfile.mkdtemp(prefix="nucleus_experts_")
    store = ExpertTierStore(moe.w1.data, moe.w2.data,
                            vram_capacity=2, ram_capacity=3,
                            device="cpu", disk_dir=disk)
    print("[分层] 初始（构造）:", store.tiers())

    moe.tier_store = store
    out = moe(x)

    diff = (out - ref).abs().max().item()
    print(f"[数值] tiered vs 原 MoEFFN 最大绝对误差 = {diff:.3e}")
    assert B.torch.allclose(out, ref, atol=1e-5), "多级存储改变了输出，违反 colibri 语义原则"

    # 3) 分层驻留：让专家 7 成为热点，rebalance 后应进入 VRAM
    for _ in range(50):
        store.note([7])
    store.rebalance()
    print("[分层] 专家 7 加热后:", store.tiers())
    assert 7 in store.tiers()["vram"], "热点专家应驻留 VRAM"

    # 4) 磁盘冷专家按需加载，数值不丢
    vram_bytes = store.resident_bytes(TIER_VRAM)
    disk_experts = store.tiers()["disk"]
    print(f"[显存] VRAM 驻留 {vram_bytes} 字节；Disk 层专家 {disk_experts}")
    assert disk_experts, "应有冷专家被 offload 到磁盘"
    e = disk_experts[0]
    w1, w2 = store.materialize(e, "cpu")
    assert (w1 - moe.w1.data[e].cpu()).abs().max().item() < 1e-6
    assert (w2 - moe.w2.data[e].cpu()).abs().max().item() < 1e-6
    print(f"[加载] 冷专家 {e} 从磁盘按需加载成功，w1 shape={tuple(w1.shape)}，数值一致")

    print("OK: 全部断言通过")


if __name__ == "__main__":
    main()
