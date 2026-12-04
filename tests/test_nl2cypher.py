from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError, LLMUnavailableError, UnsafeQueryError
from contexts.medical_qa.domain.graph.nl2cypher import (
    NL2Cypher,
    bind_entity_params,
    extract_cypher,
)
from tests.fake_ports import FakeLLM


def test_extract_from_fenced_block():
    raw = "```cypher\nMATCH (d:Disease) RETURN d.name AS name LIMIT 5\n```"
    assert extract_cypher(raw).startswith("MATCH")
    assert "```" not in extract_cypher(raw)


def test_extract_from_plain_text_with_explanation():
    raw = "好的，查询如下：\nMATCH (d:Disease) RETURN d.name LIMIT 5"
    assert extract_cypher(raw).startswith("MATCH")


def test_extract_rejects_empty():
    with pytest.raises(InvalidQueryError):
        extract_cypher("   ")


def test_generate_returns_validated_query():
    llm = FakeLLM("MATCH (d:Disease {name: $name})-[:has_symptom]->(s) RETURN s.name AS name LIMIT 10")
    q = NL2Cypher(llm).generate("高血压有什么症状", name="高血压")
    assert q.intent == "NL2CYPHER"
    assert q.params["name"] == "高血压"
    assert "LIMIT" in q.cypher


def test_generate_blocks_write_cypher():
    llm = FakeLLM("MATCH (n) DETACH DELETE n RETURN 1")
    with pytest.raises(UnsafeQueryError):
        NL2Cypher(llm).generate("删库", name="x")


def test_generate_requires_name_when_used():
    llm = FakeLLM("MATCH (d:Disease {name: $name}) RETURN d.name")
    with pytest.raises(InvalidQueryError):
        NL2Cypher(llm).generate("高血压")


def test_generate_wraps_llm_failure():
    llm = FakeLLM(raises=RuntimeError("401 Unauthorized"))
    with pytest.raises(LLMUnavailableError):
        NL2Cypher(llm).generate("高血压是什么", name="高血压")

def test_entity_params_are_bound_by_index():
    # 多实体：$name1 / $name2 分别绑定到第一个、第二个实体
    bound = bind_entity_params(
        "MATCH (a:Disease {name: $name1})-[:has_symptom]->(s:Symptom {name: $name2}) "
        "RETURN a.name AS name",
        ["腹痛", "发热"],
    )
    assert bound == {"name1": "腹痛", "name2": "发热"}


def test_legacy_single_name_still_binds():
    assert bind_entity_params("MATCH (d {name: $name}) RETURN d.name", ["腹痛"]) == {
        "name": "腹痛"
    }


def test_param_index_beyond_resolved_entities_is_rejected():
    with pytest.raises(InvalidQueryError) as exc:
        bind_entity_params("MATCH (d {name: $name2}) RETURN d.name", ["腹痛"])
    assert "only 1 entities" in str(exc.value)


def test_entity_param_without_entity_is_rejected():
    with pytest.raises(InvalidQueryError):
        bind_entity_params("MATCH (d {name: $name1}) RETURN d.name", [])