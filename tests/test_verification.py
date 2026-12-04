"""执行前验证（V3 结构白名单 / V5 参数化 / V6 返回列 / V7 边方向 / V8 属性归属）。"""

from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError, ShapeRejectedError
from contexts.medical_qa.domain.graph.verification import (
    extract_names,
    verify_anchor_shape,
    verify_schema,
)
from contexts.medical_qa.domain.model import GraphSchema

SCHEMA = GraphSchema(
    labels=frozenset({"Disease", "Symptom", "Drug"}),
    relations=frozenset({"has_symptom", "recommand_drug"}),
)


def test_extract_names_finds_labels_and_relations():
    labels, relations = extract_names(
        "MATCH (d:Disease)-[:has_symptom]->(x:Symptom) RETURN x.name AS name"
    )
    assert labels == {"Disease", "Symptom"}
    assert relations == {"has_symptom"}


def test_valid_query_passes():
    verify_schema(
        "MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        SCHEMA,
    )


def test_fabricated_label_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema("MATCH (d:药品) RETURN d.name AS name", SCHEMA)
    assert "label" in str(exc.value)


def test_fabricated_relation_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema("MATCH (d:Disease)-[:导致]->(x:Symptom) RETURN x.name AS name", SCHEMA)
    assert "relation" in str(exc.value)


def test_literal_entity_name_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema('MATCH (d:Disease {name: "高血压"}) RETURN d.name AS name', SCHEMA)
    assert "$name" in str(exc.value)


def test_missing_display_column_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema("MATCH (d:Disease) RETURN count(d) AS total", SCHEMA)
    assert "name or title" in str(exc.value)


def test_title_column_is_accepted():
    verify_schema("MATCH (d:Disease) RETURN d.desc AS title", SCHEMA)


def test_unknown_schema_skips_structure_check():
    # schema 为空表示结构未知：放行，由调用方记 notes
    verify_schema("MATCH (d:Whatever)-[:whatever]->(x:Thing) RETURN x.name AS name", GraphSchema())


def test_display_column_can_be_disabled():
    verify_schema("MATCH (d:Disease) RETURN count(d) AS total", SCHEMA, require_display_column=False)


# --- V7 边方向 / V8 属性归属 ---

RICH = GraphSchema(
    labels=frozenset({"Disease", "Symptom", "Drug", "Producer"}),
    relations=frozenset({"has_symptom", "drugs_of"}),
    edges=frozenset(
        {("Disease", "has_symptom", "Symptom"), ("Drug", "drugs_of", "Producer")}
    ),
    node_properties={
        "Disease": frozenset({"name", "desc"}),
        "Symptom": frozenset({"name"}),
    },
)


def test_declared_edge_passes():
    verify_schema(
        "MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        RICH,
    )


def test_reversed_edge_is_rejected():
    # 症状指向疾病：语法、标签、关系名全对，Neo4j 只会返回空集
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema(
            "MATCH (s:Symptom)-[:has_symptom]->(d:Disease {name: $name}) RETURN d.name AS name",
            RICH,
        )
    assert "edge not allowed" in str(exc.value)


def test_reversed_arrow_form_is_understood():
    # (s)<-[:has_symptom]-(d) 与 (d)-[:has_symptom]->(s) 等价，不能误杀
    verify_schema(
        "MATCH (s:Symptom)<-[:has_symptom]-(d:Disease {name: $name}) RETURN s.name AS name",
        RICH,
    )


def test_edge_with_bare_alias_is_not_checked():
    # 一端没写标签就判不了方向：放行（宁可漏检，不可误杀）
    verify_schema(
        "MATCH (d:Disease {name: $name})-[:has_symptom]->(x) RETURN x.name AS name",
        RICH,
    )


def test_declared_property_passes():
    verify_schema("MATCH (d:Disease {name: $name}) RETURN d.desc AS name", RICH)


def test_unknown_property_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        verify_schema("MATCH (d:Disease {name: $name}) RETURN d.主治 AS name", RICH)
    assert "property not allowed" in str(exc.value)


def test_property_on_unlabelled_alias_is_not_checked():
    verify_schema("MATCH (d:Disease {name: $name}) RETURN d.主治 AS name", SCHEMA)

# --- V10 多实体形状 ---

INTERSECTION = (
    "MATCH (d:Disease)-[:has_symptom]->(s1:Symptom {name: $name1}),"
    " (d)-[:has_symptom]->(s2:Symptom {name: $name2})"
    " RETURN d.name AS name"
)
COMPARISON = (
    "MATCH (a:Disease {name: $name1}), (b:Disease {name: $name2})"
    " RETURN a.name AS name"
)


def test_intersection_shape_passes():
    verify_anchor_shape(INTERSECTION, 2)


def test_two_disjoint_matches_are_rejected():
    # 灰度首轮那 2 道「A 和 B」比较题就是这种形状：两个互不相干的 MATCH
    with pytest.raises(ShapeRejectedError):
        verify_anchor_shape(COMPARISON, 2)


def test_single_anchor_skips_shape_check():
    verify_anchor_shape(COMPARISON, 1)