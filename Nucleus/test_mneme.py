"""test_mneme：Mneme 语义记忆层测试。

覆盖：几何平均派生量 / 关系状态 / 重要性加权 / 情绪加权 / 时间衰减 /
淘汰 / 来源标记 / 语义向量检索。全部纯 Python，不依赖 torch。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "nucleus"))

from mneme import MnemeStore, PersonModel, _geomean  # noqa: E402


def test_geomean():
    # 合取逻辑：任一维度为 0 则整体为 0
    assert _geomean([0.5, 0.0, 0.5]) == 0.0
    assert 0.0 < _geomean([0.5, 0.6, 0.7]) <= 1.0
    assert abs(_geomean([1.0, 1.0, 1.0]) - 1.0) < 1e-9


def test_person_derived():
    p = PersonModel("a", familiarity=0.6, trust=0.8, attachment=0.7, expected_presence=0.5)
    s1 = p.significance
    assert 0.0 < s1 <= 1.0
    # 信任上升 → 重要度上升
    p2 = PersonModel("a", familiarity=0.6, trust=1.0, attachment=0.7, expected_presence=0.5)
    assert p2.significance > s1
    # 完全不信任 → 重要度 = 0（合取），进而分离代价 = 0
    p3 = PersonModel("a", familiarity=0.6, trust=0.0, attachment=0.7, expected_presence=0.5)
    assert p3.significance == 0.0
    assert p3.loss_cost == 0.0


def test_person_update_is_lerp():
    s = MnemeStore()
    p = s.person("alice")
    p.trust = 0.0
    s.update_person("alice", rate=0.3, trust=0.9)
    # lerp 平滑：0 + 0.3*(0.9-0) = 0.27，而非直接赋值 0.9
    assert abs(p.trust - 0.27) < 1e-6


def test_importance_ranking():
    s = MnemeStore(decay=1.0)
    s.add("我喜欢蓝色", importance=1.0)
    s.add("我喜欢蓝色", importance=5.0)
    hits = s.query("我喜欢蓝色")
    assert hits[0][1].importance == 5.0  # 相同相似度下，重要性高者排前


def test_emotion_ranking():
    s = MnemeStore(decay=1.0)
    s.add("我的狗叫旺财", importance=1.0, emotion=0.0)
    s.add("我的狗叫旺财", importance=1.0, emotion=0.9)
    hits = s.query("我的狗叫旺财")
    assert hits[0][1].emotion == 0.9  # 情绪残留高者排前


def test_recency_decay():
    s = MnemeStore(decay=0.5)  # 每小时衰减一半
    s.add("记忆X")
    s.add("记忆X")
    s.items[0].last_access = time.time() - 3600  # 第一条设为 1 小时前
    hits = s.query("记忆X")
    assert hits[0][1] is s.items[1]  # 新近者排前


def test_evict():
    s = MnemeStore(capacity=2, decay=1.0)
    s.add("A", importance=1.0)
    s.add("B", importance=2.0)
    s.add("C", importance=3.0)  # 触发淘汰
    assert len(s.items) == 2
    texts = [it.text for it in s.items]
    assert "A" not in texts  # 重要性最低的 A 被淘汰


def test_source_marking():
    s = MnemeStore()
    s.add("真实经历", source="remembered")
    s.add("脑补内容", source="inferred")
    hits = s.query("真实经历")
    assert hits[0][1].source == "remembered"


def test_semantic_embed():
    # 所有文本映射到相同向量：n-gram 上不同的文本，语义向量检索仍能命中
    def embed(t):
        return [1.0, 0.0]

    s = MnemeStore(embed_fn=embed, decay=1.0)
    s.add("完全不同的文本A")
    s.add("完全不同的文本B")
    hits = s.query("完全不同的文本C")
    # 若走 n-gram，C 与 A/B 的 jaccard=0 检索不到；走语义向量则 cosine=1 命中
    assert len(hits) == 2


def test_relation_filter():
    s = MnemeStore(decay=1.0)
    s.add("关于小明的事", relations=("ming",))
    s.add("关于小红的事", relations=("hong",))
    hits = s.query("事", relations=("ming",))
    assert all("ming" in it.relations for _, it in hits)
    assert all("hong" not in it.relations for _, it in hits)


if __name__ == "__main__":
    test_geomean()
    test_person_derived()
    test_person_update_is_lerp()
    test_importance_ranking()
    test_emotion_ranking()
    test_recency_decay()
    test_evict()
    test_source_marking()
    test_semantic_embed()
    test_relation_filter()
    print("mneme 测试全部通过 (10/10)")
