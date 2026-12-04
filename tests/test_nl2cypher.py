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
    llm = FakeLLM(
        "MATCH (d:Disease {name:'高血压'})-[:has_symptom]->(s) RETURN s.name AS name LIMIT 10"
    )
    q = NL2Cypher(llm).generate("高血压有什么症状")
    assert q.intent == "NL2CYPHER"
    assert q.params == {"limit": 20}
    assert "LIMIT" in q.cypher


def test_generate_accepts_literal_entity_names():
    # 实体名直接写字面量是新的正常形态：不再注入 $nameN，也不再有「禁止字面量」校验
    llm = FakeLLM(
        "MATCH (d:Disease)-[:has_symptom]->(s1:Symptom {name:'腹痛'}), "
        "(d)-[:has_symptom]->(s2:Symptom {name:'发烧'}) "
        "RETURN DISTINCT d.name AS name LIMIT 30"
    )
    q = NL2Cypher(llm).generate("腹痛和发烧都可能是什么病")
    assert "'腹痛'" in q.cypher
    assert "$name" not in q.cypher


def test_prompt_asks_for_literals_not_params():
    # 规则 2 从「用 $nameN 参数」改成了「写单引号字面量」，这是交集能生成的前提
    llm = FakeLLM("MATCH (d:Disease) RETURN d.name AS name LIMIT 5")
    NL2Cypher(llm).generate("哪些病的症状是腹痛")
    system, _ = llm.prompts[0]
    assert "字面量" in system
    assert "$name1" not in system


def test_generate_blocks_write_cypher():
    llm = FakeLLM("MATCH (n) DETACH DELETE n RETURN 1")
    with pytest.raises(UnsafeQueryError):
        NL2Cypher(llm).generate("删库")


def test_generate_wraps_llm_failure():
    llm = FakeLLM(raises=RuntimeError("401 Unauthorized"))
    with pytest.raises(LLMUnavailableError):
        NL2Cypher(llm).generate("高血压是什么")
