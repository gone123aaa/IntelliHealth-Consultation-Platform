from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import InvalidQueryError, UnsafeQueryError
from contexts.medical_qa.domain.graph.validator import (
    apply_limit,
    effective_skip,
    page,
    prepare,
    validate,
)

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


BASE = "MATCH (d:Disease)-[:has_symptom]->(x:Symptom) RETURN DISTINCT x.name AS name LIMIT 30"


def test_page_orders_then_skips_then_limits():
    out = page(BASE, 30, 30)
    assert out.index("ORDER BY name") < out.index("SKIP 30") < out.index("LIMIT 30")
    # 旧 LIMIT 必须被剥掉，否则会出现两个 LIMIT
    assert out.count("LIMIT") == 1


def test_page_strips_previous_skip():
    once = page(BASE, 30, 30)
    twice = page(once, 60, 30)
    assert twice.count("LIMIT") == 1
    assert twice.count("ORDER BY name") == 1
    assert "SKIP 60" in twice
    assert effective_skip(twice) == 60
