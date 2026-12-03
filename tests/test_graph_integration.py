from __future__ import annotations

import pytest

from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import Entity, EntityLabel
from contexts.medical_qa.infrastructure.config import get_settings
from contexts.medical_qa.infrastructure.neo4j_graph import Neo4jEntityCatalog, Neo4jGraph

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def graph() -> Neo4jGraph:
    g = Neo4jGraph(get_settings())
    if not g.healthy():
        pytest.skip("neo4j not reachable")
    yield g
    g.close()


def test_disease_symptom(graph: Neo4jGraph):
    q = build_query(Intent.DISEASE_SYMPTOM, Entity("感冒", EntityLabel.DISEASE))
    result = graph.execute(q)
    assert result.rows, "感冒 应该有症状数据"
    assert "name" in result.columns


def test_property_cause(graph: Neo4jGraph):
    q = build_query(Intent.DISEASE_CAUSE, Entity("高血压", EntityLabel.DISEASE))
    result = graph.execute(q)
    assert result.rows
    assert result.rows[0]["cause"]


def test_symptom_to_disease(graph: Neo4jGraph):
    q = build_query(Intent.SYMPTOM_DISEASE, Entity("咳嗽", EntityLabel.SYMPTOM))
    result = graph.execute(q)
    assert result.rows
    assert len(result.rows) <= 20


def test_do_eat_fallback_chain(graph: Neo4jGraph):
    q = build_query(Intent.DISEASE_DO_EAT, Entity("高血压", EntityLabel.DISEASE))
    result = graph.execute(q)
    assert result.rows


def test_query_hits_only_read_access(graph: Neo4jGraph):
    from contexts.medical_qa.domain.errors import UnsafeQueryError
    from contexts.medical_qa.domain.model import GraphQuery

    with pytest.raises(UnsafeQueryError):
        graph.execute(GraphQuery(cypher="MATCH (n) DETACH DELETE n RETURN 1"))


def test_entity_catalog_loads(graph: Neo4jGraph):
    catalog = Neo4jEntityCatalog(graph)
    names = catalog.names()
    assert len(names[EntityLabel.DISEASE]) > 8000
    assert len(names[EntityLabel.SYMPTOM]) > 5000
    assert "高血压" in names[EntityLabel.DISEASE]
    # 二次读取命中缓存
    assert catalog.names() is names
