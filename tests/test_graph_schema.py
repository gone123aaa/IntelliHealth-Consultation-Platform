"""P1：图谱结构声明（schema 单一真源 + 漂移告警）。

验收点（docs/08 §5.1）：
- 提示词由声明生成，7 个标签 / 10 类关系全部出现，且带只读与参数化约束。
- 运行时结构与声明不一致时只报漂移，不抛异常。
"""

from __future__ import annotations

from contexts.medical_qa.domain.graph.schema import (
    MEDICAL_GRAPH_SCHEMA,
    DriftTracker,
    GraphSchemaSpec,
)
from contexts.medical_qa.domain.model import GraphSchema


def test_declared_shape_matches_graph():
    assert len(MEDICAL_GRAPH_SCHEMA.labels) == 7
    assert len(MEDICAL_GRAPH_SCHEMA.relations) == 10
    assert MEDICAL_GRAPH_SCHEMA.labels[0] == "Disease"
    assert "drugs_of" in MEDICAL_GRAPH_SCHEMA.relations


def test_property_map_strips_list_marker():
    # V8 要按标签判断属性归属，列表标注「(列表)」不能带进比较
    mapping = MEDICAL_GRAPH_SCHEMA.property_map
    assert "cure_department" in mapping["Disease"]
    assert "cure_department(列表)" not in mapping["Disease"]
    assert set(mapping) == set(MEDICAL_GRAPH_SCHEMA.labels)


def test_edges_are_declared():
    assert ("Disease", "has_symptom", "Symptom") in MEDICAL_GRAPH_SCHEMA.relation_edges
    assert ("Drug", "drugs_of", "Producer") in MEDICAL_GRAPH_SCHEMA.relation_edges


def test_prompt_contains_all_nodes_and_edges():
    prompt = MEDICAL_GRAPH_SCHEMA.prompt()
    for label in MEDICAL_GRAPH_SCHEMA.labels:
        assert f"- {label}:" in prompt
    for subject, relation, obj in MEDICAL_GRAPH_SCHEMA.relation_edges:
        assert f"({subject})-[:{relation}]->({obj})" in prompt
    assert "只输出一段 Cypher" in prompt
    # 实体名写字面量（2026-12 起）；规则里不能再出现 $name 参数
    assert "{name:'腹痛'}" in prompt
    assert "$name" not in prompt
    assert "AS name" in prompt


def test_drift_reports_missing_label_and_relation():
    actual = GraphSchema(
        labels=frozenset({"Disease", "Symptom", "Drug", "Food", "Check", "Department"}),
        relations=frozenset({"has_symptom", "do_eat"}),
    )
    drift = MEDICAL_GRAPH_SCHEMA.drift(actual)
    assert "label:Producer" in drift
    assert "relation:recommand_drug" in drift
    assert not any(item.startswith("label:Disease") for item in drift)


def test_drift_is_silent_when_schema_unknown():
    # 结构未知时放行：可用性优先，调用方不会因此判定为漂移
    assert MEDICAL_GRAPH_SCHEMA.drift(GraphSchema()) == ()


def test_drift_reports_missing_property():
    # 属性只到「全局属性键」级别：能发现改名/删除，不能证明挂在某个标签上
    actual = GraphSchema(
        labels=frozenset(MEDICAL_GRAPH_SCHEMA.labels),
        relations=frozenset(MEDICAL_GRAPH_SCHEMA.relations),
        properties=frozenset({"name", "desc", "cause"}),
    )
    drift = MEDICAL_GRAPH_SCHEMA.drift(actual)
    assert "property:cure_prob" in drift
    assert "property:cure_way" in drift  # 声明里的「(列表)」标注已剥掉
    assert not any(item == "property:name" for item in drift)


def test_drift_skips_properties_when_unknown():
    # 属性集合为空表示「不校验属性」，与 GraphSchema 既有语义一致
    actual = GraphSchema(labels=frozenset(MEDICAL_GRAPH_SCHEMA.labels))
    assert not any(item.startswith("property:") for item in MEDICAL_GRAPH_SCHEMA.drift(actual))


def test_drift_tracker_only_reports_new_items():
    tracker = DriftTracker()
    assert tracker.fresh(("label:Producer", "label:Drug")) == ("label:Drug", "label:Producer")
    # 同一批漂移第二轮不再重复报
    assert tracker.fresh(("label:Producer", "label:Drug")) == ()
    # 替换语义：消失后再出现要重新报
    assert tracker.fresh(()) == ()
    assert tracker.fresh(("label:Producer",)) == ("label:Producer",)


def test_declaration_order_is_stable():
    spec = GraphSchemaSpec(
        node_properties={"Disease": ("name",), "Drug": ("name",)},
        relation_edges=(("Disease", "recommand_drug", "Drug"),),
    )
    assert spec.labels == ("Disease", "Drug")
    assert spec.relations == ("recommand_drug",)
    assert spec.properties == ("name",)
