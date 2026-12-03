"""执行前验证（V3 结构白名单 / V5 参数化 / V6 返回列）。"""

from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError
from contexts.medical_qa.domain.graph.verification import extract_names, verify_schema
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
