"""Hippocampus（海马体）：外部长期记忆 + 自动升降权（反馈闭环）。

把「会反复用到的经验」从权重里外置成可自动升降权的长期记忆：
- 皮层工作记忆 = HelixSSM 状态（短、序列内、被动衰减）；
- 海马体长期记忆 = 本模块（长、跨会话、主动升降权）。

核心闭环（Hebbian）：「回忆结果能反写记忆」——
    recall(query) 只检索不立即强化；reinforce(memory_id, adopted) 用采纳 / 未采纳
    反写权重：adopted=True 升权（hits+1、importance 微升），False 降权（importance 微降）。
    冲突用 mark_conflict 大幅降权并标 source=inferred（抗幻觉）。

在 MnemeStore 评分与淘汰之上，只补「惊奇度初始化 + 采纳反馈闭环」，
不把海马体逻辑塞进 mneme.py（后者保持端侧纯 Python、无 torch 依赖）。

设计文档：docs/hippocampus.md
"""
from .mneme import MnemeStore, SOURCE_INFERRED


class Hippocampus:
    """组合 MnemeStore，补上「存 → 检索 → 用 → 反写」的反馈闭环。

    memory_id 为 Hippocampus 自增的稳定标识（MnemeStore 的 items 会因淘汰而
    重排 / 删除，故不用下标；用 id(item) 建映射，Hippocampus 持有强引用防 GC）。
    """

    def __init__(self, store=None, capacity=256, decay=0.999, embed_fn=None,
                 surprise_scale=1.0):
        self.store = store or MnemeStore(capacity=capacity, decay=decay,
                                         embed_fn=embed_fn)
        self.surprise_scale = surprise_scale
        self._next_id = 0
        self._by_mid = {}        # memory_id -> MemoryItem
        self._mid_by_id = {}     # id(item) -> memory_id

    # ---- 写入（含惊奇度初始化）----
    def remember(self, text, *, importance=None, surprise=None, emotion=0.0,
                 relations=(), vec=None):
        """写入一条长期记忆，返回 memory_id。

        surprise（惊奇度，如世界模型预测误差）会被折算进 importance：
        「违反预期的事记得牢」。显式传 importance 时忽略 surprise。
        """
        if importance is None:
            importance = 1.0
            if surprise is not None:
                importance = max(1.0, 1.0 + self.surprise_scale * float(surprise))
        item = self.store.add(text, importance=importance, emotion=emotion,
                              relations=relations, vec=vec)
        return self._register(item)

    # ---- 检索（不立即强化）----
    def recall(self, query, *, top_k=4, min_score=0.0, relations=None):
        """检索最相关记忆，返回 [(score, memory_id, text), ...]。

        只检索不强化（touch=False），是否强化由 reinforce() 决定。
        """
        results = self.store.query(query, top_k=top_k, min_score=min_score,
                                   relations=relations, touch=False)
        out = []
        for score, item in results:
            out.append((score, self._register(item), item.text))
        return out

    # ---- 反馈闭环：采纳升权 / 未采纳降权 ----
    def reinforce(self, memory_id, adopted=True, rate=0.05,
                  importance_max=5.0, importance_min=0.05):
        """反写一条记忆的权重。

        adopted=True  ：hits+1、importance 微升（用到的经验被强化）。
        adopted=False ：importance 微降（召回未采纳 → 渐进消退）。
        返回是否命中该 memory_id。
        """
        item = self._by_mid.get(memory_id)
        if item is None:
            return False
        if adopted:
            item.hits += 1
            item.importance = min(item.importance + rate, importance_max)
        else:
            item.importance = max(item.importance - rate, importance_min)
        return True

    # ---- 冲突检测：新事实矛盾 → 大幅降权 + 标 inferred ----
    def mark_conflict(self, memory_id, rate=0.3):
        """标记一条记忆与现实冲突：降权并把来源改为 inferred（抗幻觉）。"""
        item = self._by_mid.get(memory_id)
        if item is None:
            return False
        item.importance = max(item.importance - rate, 0.05)
        item.source = SOURCE_INFERRED
        return True

    # ---- 观测 ----
    def inspect(self, memory_id):
        """返回 (text, importance, hits, source)，用于验证升降权是否生效。"""
        item = self._by_mid.get(memory_id)
        if item is None:
            return None
        return (item.text, item.importance, item.hits, item.source)

    # ---- 内部：给 item 分配稳定 id ----
    def _register(self, item):
        key = id(item)
        mid = self._mid_by_id.get(key)
        if mid is None:
            mid = self._next_id
            self._next_id += 1
            self._by_mid[mid] = item
            self._mid_by_id[key] = mid
        return mid


if __name__ == "__main__":
    # 自检：采纳升权 / 未采纳降权 / 冲突降权，且 recall 不立即强化。
    hc = Hippocampus(capacity=32, decay=1.0)  # decay=1 关时间衰减，便于验证
    m0 = hc.remember("我喜欢蓝色")
    m1 = hc.remember("我的狗叫旺财")
    m2 = hc.remember("我在北京工作", surprise=5.0)  # 惊奇度初始化 → importance 升

    print("惊奇度初始化 importance：", hc.inspect(m2)[1], "（应 >1.0）")

    # recall 不立即强化：召回前后 hits 应不变
    before = hc.inspect(m0)[2]
    hits = hc.recall("你喜欢什么颜色")
    after = hc.inspect(m0)[2]
    print("recall 后 hits 不变：", before == after, f"({before} -> {after})")

    # 采纳升权
    _, mid, _ = hits[0]
    hc.reinforce(mid, adopted=True)
    t, imp, h, _ = hc.inspect(mid)
    print("采纳一次：", t, "hits=", h, "importance=", round(imp, 3))

    # 未采纳降权
    hc.reinforce(mid, adopted=False)
    print("未采纳一次：importance=", round(hc.inspect(mid)[1], 3))

    # 冲突降权 + 标 inferred
    hc.mark_conflict(mid)
    print("冲突后：importance=", round(hc.inspect(mid)[1], 3),
          "source=", hc.inspect(mid)[3])
