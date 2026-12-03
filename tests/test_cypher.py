from __future__ import annotations

import pytest

from contexts.medical_qa.domain.graph.cypher import build_count, build_query
from contexts.medical_qa.domain.graph.validator import validate
from contexts.medical_qa.domain.intent.taxonomy import GRAPH_INTENTS, SPECS, Intent
from contexts.medical_qa.domain.model import Entity, EntityLabel

ENTITY_BY_LABEL = {
    EntityLabel.DISEASE: Entity(name="高血压", label=EntityLabel.DISEASE),
    EntityLabel.SYMPTOM: Entity(name="咳嗽", label=EntityLabel.SYMPTOM),
    EntityLabel.DRUG: Entity(name="阿莫西林", label=EntityLabel.DRUG),
    EntityLabel.FOOD: Entity(name="深海鱼", label=EntityLabel.FOOD),
    EntityLabel.CHECK: Entity(name="血常规", label=EntityLabel.CHECK),
    EntityLabel.DEPARTMENT: Entity(name="心内科", label=EntityLabel.DEPARTMENT),
    EntityLabel.PRODUCER: Entity(name="华润三九", label=EntityLabel.PRODUCER),
}


@pytest.mark.parametrize("intent", GRAPH_INTENTS)
def test_every_graph_intent_builds_valid_query(intent: Intent):
    spec = SPECS[intent]
    entity = ENTITY_BY_LABEL[spec.subject]
    query = build_query(intent, entity, limit=20)
    assert "$name" in query.cypher
    assert query.params["name"] == entity.name
    assert query.intent == intent.value
    validate(query.cypher)


def test_disease_symptom_direction():
    q = build_query(Intent.DISEASE_SYMPTOM, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert "(d:Disease {name: $name})-[:has_symptom]->(x:Symptom)" in q.cypher


def test_symptom_disease_direction_is_reversed():
    q = build_query(Intent.SYMPTOM_DISEASE, ENTITY_BY_LABEL[EntityLabel.SYMPTOM])
    assert "(x:Disease)-[:has_symptom]->(s:Symptom {name: $name})" in q.cypher


def test_property_intent_returns_property():
    q = build_query(Intent.DISEASE_CAUSE, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert "d.cause AS cause" in q.cypher
    assert "LIMIT" in q.cypher.upper()


def test_multi_relation_drug_query():
    q = build_query(Intent.DISEASE_DRUG, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert "recommand_drug|command_drug" in q.cypher


def test_do_eat_has_recommand_eat_fallback():
    q = build_query(Intent.DISEASE_DO_EAT, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert "do_eat" in q.cypher
    assert q.fallback is not None
    assert "recommand_eat" in q.fallback.cypher


def test_food_do_eat_fallback_is_reversed():
    q = build_query(Intent.FOOD_DO_EAT_DISEASE, ENTITY_BY_LABEL[EntityLabel.FOOD])
    assert q.fallback is not None
    assert "(x:Disease)-[:recommand_eat]->(s:Food {name: $name})" in q.fallback.cypher


def test_department_has_property_fallback():
    q = build_query(Intent.DISEASE_DEPARTMENT, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert q.fallback is not None
    assert "cure_department" in q.fallback.cypher


def test_unknown_intent_raises():
    with pytest.raises(ValueError):
        build_query(Intent.OPEN_QUESTION, ENTITY_BY_LABEL[EntityLabel.DISEASE])


def test_no_fallback_for_plain_intent():
    q = build_query(Intent.DISEASE_SYMPTOM, ENTITY_BY_LABEL[EntityLabel.DISEASE])
    assert q.fallback is None


def test_build_count_shares_the_match_clause():
    # 计数查询必须和列表查询同根：同一段 MATCH，只换 RETURN
    q = build_count(Intent.SYMPTOM_DISEASE, ENTITY_BY_LABEL[EntityLabel.SYMPTOM])
    assert q is not None
    assert "count(DISTINCT x.name)" in q.cypher
    assert "MATCH (x:Disease)-[:has_symptom]->(s:Symptom {name: $name})" in q.cypher
    validate(q.cypher)


def test_build_count_skips_property_intent():
    assert build_count(Intent.DISEASE_DESC, ENTITY_BY_LABEL[EntityLabel.DISEASE]) is None
