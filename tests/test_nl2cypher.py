from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError, LLMUnavailableError, UnsafeQueryError
from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher, extract_cypher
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
