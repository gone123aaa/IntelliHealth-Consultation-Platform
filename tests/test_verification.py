"""执行前验证（V3 结构白名单 / V6 返回列 / V7 边方向 / V8 属性归属）。"""

from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError
from contexts.medical_qa.domain.graph.verification import (
    extract_names,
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


def test_literal_entity_name_is_accepted():
    # 2026-12 起实体名就是写字面量：这条曾经是「必须参数化」的反例，现在是正常形态
    verify_schema(
        "MATCH (d:Disease {name:'腹痛'})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        SCHEMA,
    )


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
