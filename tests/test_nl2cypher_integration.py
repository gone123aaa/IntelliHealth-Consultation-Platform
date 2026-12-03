from __future__ import annotations

import pytest

from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.domain.graph.validator import validate
from contexts.medical_qa.infrastructure.config import get_settings
from contexts.medical_qa.infrastructure.llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.neo4j_graph import Neo4jGraph

pytestmark = pytest.mark.integration

QUESTIONS = [
    ("高血压会导致哪些并发症", "高血压"),
    ("列出与咳嗽有关的疾病", "咳嗽"),
]


@pytest.fixture(scope="module")
def graph():
    g = Neo4jGraph(get_settings())
    if not g.healthy():
        pytest.skip("neo4j not reachable")
    yield g
    g.close()


@pytest.mark.parametrize("question,name", QUESTIONS)
def test_nl2cypher_is_valid_and_executable(graph, question, name):
    settings = get_settings()
    if not settings.llm_configured:
        pytest.skip("llm not configured")
    query = NL2Cypher(DeepSeekLLM(settings), limit=10).generate(question, name=name)
    validate(query.cypher)
    result = graph.execute(query)
    assert result.rows
    assert "name" in result.columns
