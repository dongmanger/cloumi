"""多级存储专家管理器（借鉴 colibri 的 AI memory multitiering）。

colibri 把 VRAM / RAM / 存储视为单一多级层级，按路由热度把 MoE 专家流式
加载到合适层级，让大模型不依赖稀缺硬件也能跑。本模块把这一思想落到
Nucleus 的 MoEFFN 上：

- VRAM：热点专家常驻 GPU，命中零搬移；
- RAM ：温点专家驻留 CPU 内存，命中时按需搬到 GPU；
- Disk：冷点专家序列化到磁盘，命中时才反序列化。

核心原则（对齐 colibri 的「不静默改变语义」）：分层只改变专家权重「放在
哪」，绝不改变数值或路由语义——默认不量化，搬移用等价的 .to()/save-load，
结果与原 MoEFFN 完全一致。

ColdPack（冷打包）是显式可选的例外：`disk_bits>0` 时 Disk 层专家以低比特
对称量化打包存盘（磁盘读字节减半，降 τ=RC 的 C）。冷专家被路由命中的频率
低，量化误差影响最小；此时数值偏差仅存在于冷专家，热/温专家仍逐位一致。
"""
from __future__ import annotations

import os
import tempfile

from . import backend as B

TIER_VRAM = 0
TIER_RAM = 1
TIER_DISK = 2
TIER_NAMES = {TIER_VRAM: "vram", TIER_RAM: "ram", TIER_DISK: "disk"}


class ExpertTierStore:
    """把 MoE 专家权重按路由热度在 VRAM / RAM / Disk 之间动态驻留。

    w1/w2 形如 [n_experts, in, hidden] / [n_experts, hidden, out]，构造时按
    专家切分为独立单元（CPU 上各存一份），后续按热度搬移。
    """

    def __init__(self, w1, w2, vram_capacity=2, ram_capacity=None,
                 device="cpu", disk_dir=None, disk_bits=0):
        w1 = w1.detach().cpu()
        w2 = w2.detach().cpu()
        assert w1.shape[0] == w2.shape[0], "专家数不一致"
        self.n_experts = int(w1.shape[0])
        self.dim = int(w1.shape[1])
        self.hidden = int(w1.shape[2])
        self.vram_capacity = int(vram_capacity)
        # 未指定 RAM 容量时，除 VRAM 外全部放 RAM（默认不做磁盘 offload）
        self.ram_capacity = self.n_experts if ram_capacity is None else int(ram_capacity)
        self.device = device
        self.disk_dir = disk_dir or os.path.join(tempfile.gettempdir(), "nucleus_experts")
        os.makedirs(self.disk_dir, exist_ok=True)
        # ColdPack（冷打包）：disk_bits>0 时冷专家以低比特打包存盘（降 C），
        # 默认 0=不量化，保持「分层绝不改数值」的语义。
        self.disk_bits = int(disk_bits)

        self.heat = [0] * self.n_experts          # 路由热度（累计被选中 token 数）
        self._w1 = {}                              # e -> tensor（Disk 层为 None）
        self._w2 = {}
        self._tier = {}                            # e -> TIER_*
        for e in range(self.n_experts):
            self._w1[e] = w1[e].clone()
            self._w2[e] = w2[e].clone()
            self._tier[e] = TIER_RAM
        self.rebalance()

    # ---- 路由热度 ----
    def note(self, expert_ids):
        """累计一次路由命中的专家（可传标量可迭代或张量）。"""
        for e in B.torch.as_tensor(expert_ids).reshape(-1).tolist():
            self.heat[int(e)] += 1

    # ---- 驻留决策 ----
    def rebalance(self):
        """按热度降序把专家分配到 VRAM -> RAM -> Disk，并触发搬移。"""
        order = sorted(range(self.n_experts), key=lambda e: -self.heat[e])
        for rank, e in enumerate(order):
            if rank < self.vram_capacity:
                target = TIER_VRAM
            elif rank < self.vram_capacity + self.ram_capacity:
                target = TIER_RAM
            else:
                target = TIER_DISK
            if self._tier[e] != target:
                self._place(e, target)

    def _place(self, e, tier):
        w1, w2 = self._w1[e], self._w2[e]
        if w1 is None:  # 当前在磁盘，先反序列化
            w1, w2 = self._load_disk(e)
        if tier == TIER_VRAM:
            w1, w2 = w1.to(self.device), w2.to(self.device)
        elif tier == TIER_RAM:
            w1, w2 = w1.to("cpu"), w2.to("cpu")
        else:  # TIER_DISK
            self._save_disk(e)
            self._w1[e] = None
            self._w2[e] = None
            self._tier[e] = tier
            return
        self._w1[e], self._w2[e] = w1, w2
        self._tier[e] = tier

    def _disk_path(self, e):
        return os.path.join(self.disk_dir, f"expert_{e}.pt")

    def _pack(self, t):
        """ColdPack：对称逐张量 INT 打包，返回 (int8 张量, scale)。"""
        qmax = (1 << (self.disk_bits - 1)) - 1
        scale = t.abs().max().clamp(min=1e-12) / qmax
        q = (t / scale).round().clamp(-qmax, qmax).to(B.torch.int8)
        return q, float(scale.item())

    def _save_disk(self, e):
        w1 = self._w1[e].cpu().float()
        w2 = self._w2[e].cpu().float()
        if self.disk_bits > 0:
            q1, s1 = self._pack(w1)
            q2, s2 = self._pack(w2)
            B.torch.save({"q1": q1, "q2": q2, "s1": s1, "s2": s2}, self._disk_path(e))
        else:
            B.torch.save({"w1": w1, "w2": w2}, self._disk_path(e))

    def _load_disk(self, e):
        obj = B.torch.load(self._disk_path(e), map_location="cpu")
        if "q1" in obj:
            return (obj["q1"].to(B.torch.float32) * obj["s1"],
                    obj["q2"].to(B.torch.float32) * obj["s2"])
        return obj["w1"], obj["w2"]

    # ---- 按需加载 ----
    def materialize(self, e, device=None):
        """返回专家 e 在 device 上的 (w1, w2)，触发必要的加载/搬移。

        命中即升为 VRAM（cache 行为）；冷专家靠周期性 rebalance 回收，
        以保持 vram_capacity 预算不溢出（对齐 colibri 的按需加载 + 重新分层）。
        """
        device = device or self.device
        w1, w2 = self._w1[e], self._w2[e]
        if w1 is None:
            w1, w2 = self._load_disk(e)
        if w1.device != B.torch.device(device):
            w1, w2 = w1.to(device), w2.to(device)
        self._w1[e], self._w2[e] = w1, w2
        self._tier[e] = TIER_VRAM
        return w1, w2

    # ---- 观测 ----
    def tiers(self):
        """返回 {tier_name: [expert_ids]}。"""
        out = {name: [] for name in TIER_NAMES.values()}
        for e in range(self.n_experts):
            out[TIER_NAMES[self._tier[e]]].append(e)
        return out

    def resident_bytes(self, tier=None):
        """统计指定层级（或全部）当前驻留的专家权重字节数。"""
        total = 0
        for e in range(self.n_experts):
            if tier is not None and self._tier[e] != tier:
                continue
            w1 = self._w1[e]
            if w1 is not None:
                total += w1.numel() * w1.element_size()
                total += self._w2[e].numel() * self._w2[e].element_size()
        return total

    def disk_bytes(self):
        """Disk 层专家在磁盘上的实际字节数（ColdPack 打包后显著小于 fp32）。"""
        total = 0
        for e in range(self.n_experts):
            if self._tier[e] == TIER_DISK:
                total += os.path.getsize(self._disk_path(e))
        return total


if __name__ == "__main__":
    # 自检：多级存储的驻留 / 搬移 / 磁盘 round-trip 数值不丢
    import tempfile
    E, D, H = 6, 32, 64
    w1 = B.torch.randn(E, D, H)
    w2 = B.torch.randn(E, H, D)
    disk = tempfile.mkdtemp(prefix="nucleus_experts_")
    store = ExpertTierStore(w1, w2, vram_capacity=2, ram_capacity=2,
                            device="cpu", disk_dir=disk)
    print("初始分层:", store.tiers())
    # 冷专家（disk 层）反序列化后数值应与原权重一致
    cold = store.tiers()["disk"][0]
    m1, m2 = store.materialize(cold, "cpu")
    print(f"冷专家 {cold} round-trip 误差: "
          f"{(m1 - w1[cold]).abs().max().item():.3e} / "
          f"{(m2 - w2[cold]).abs().max().item():.3e}")
