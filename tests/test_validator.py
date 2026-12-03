from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError, UnsafeQueryError
from contexts.medical_qa.domain.graph.validator import apply_limit, prepare, validate

SAFE = [
    "MATCH (d:Disease {name: $name}) RETURN d.name AS name",
    "MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN DISTINCT x.name AS name LIMIT 10",
    "OPTIONAL MATCH (n) WITH n RETURN n LIMIT 5",
    "MATCH (n) WHERE n.name CONTAINS '感冒' RETURN n.name AS name",
]

UNSAFE = [
    "MATCH (n) DETACH DELETE n RETURN 1",
    "CREATE (n:Disease {name:'x'}) RETURN n",
    "MERGE (n:Disease {name:'x'}) RETURN n",
    "MATCH (n) SET n.name = 'x' RETURN n",
    "MATCH (n) REMOVE n.name RETURN n",
    "DROP INDEX foo",
    "LOAD CSV FROM 'file:///x.csv' AS row RETURN row",
    "CALL db.labels()",
    "MATCH (n) RETURN n; MATCH (m) RETURN m",
    "MATCH (n) RETURN n // comment",
    "MATCH (n) /* c */ RETURN n",
    "MATCH (n) RETURN n LIMIT 5 SET n.x = 1",
    "DELETE n",
]

INVALID = [
    "",
    "   ",
    "MATCH (n)",
    "WITH n",
]


def test_safe_queries_pass():
    for q in SAFE:
        assert validate(q)


@pytest.mark.parametrize("query", UNSAFE)
def test_unsafe_queries_blocked(query: str):
    with pytest.raises(UnsafeQueryError):
        validate(query)


@pytest.mark.parametrize("query", INVALID)
def test_invalid_queries_rejected(query: str):
    with pytest.raises(InvalidQueryError):
        validate(query)


def test_semicolon_and_comment_bypass_blocked():
    with pytest.raises(UnsafeQueryError):
        validate("MATCH (n) RETURN n; MATCH (m) RETURN m")
    # 尾部分号允许（LLM 常见输出）
    assert validate("MATCH (n) RETURN n;")


def test_apply_limit_appends_when_missing():
    out = apply_limit("MATCH (n) RETURN n", limit=7)
    assert out.endswith("LIMIT 7")


def test_apply_limit_clamps_large_limits():
    out = apply_limit("MATCH (n) RETURN n LIMIT 1000", limit=10)
    assert "LIMIT 50" in out


def test_apply_limit_keeps_small_limit():
    out = apply_limit("MATCH (n) RETURN n LIMIT 3", limit=10)
    assert out.endswith("LIMIT 3")


def test_prepare_combines_validation_and_limit():
    with pytest.raises(UnsafeQueryError):
        prepare("MATCH (n) DELETE n RETURN n")
    assert "LIMIT 20" in prepare("MATCH (n) RETURN n")
