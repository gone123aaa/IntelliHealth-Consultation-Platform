from __future__ import annotations

import pytest

from contexts.medical_qa.application.linker import LazyEntityLinker
from contexts.medical_qa.application.qa_service import QAService
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.model import AnswerStatus, EntityLabel
from contexts.medical_qa.infrastructure.config import get_settings
from contexts.medical_qa.infrastructure.neo4j_graph import Neo4jEntityCatalog, Neo4jGraph

pytestmark = pytest.mark.integration

QUESTIONS = [
    "高血压有什么症状",
    "咳嗽可能是什么疾病",
    "高血压的病因是什么",
    "高血压怎么预防",
    "高血压要治疗多久",
    "高血压怎么治疗",
    "高血压能治好吗",
    "哪些人容易得高血压",
    "高血压是什么",
    "高血压的并发症有哪些",
    "高血压不能吃什么",
    "高血压吃什么好",
    "鸡蛋对哪些疾病有好处",
    "白酒不能吃的人有哪些病",
    "感冒吃什么药",
    "感冒灵颗粒主要治疗什么疾病",
    "感冒需要做什么检查",
    "血常规检查与哪些疾病相关",
    "高血压挂什么科",
    "阿莫西林胶囊是哪个厂家生产的",
]


@pytest.fixture(scope="module")
def service() -> QAService:
    settings = get_settings()
    graph = Neo4jGraph(settings)
    if not graph.healthy():
        pytest.skip("neo4j not reachable")
    catalog = Neo4jEntityCatalog(graph)
    service = QAService(
        linker=LazyEntityLinker(catalog),
        classifier=IntentClassifier(),
        graph=graph,
        graph_limit=20,
    )
    yield service
    graph.close()


@pytest.mark.parametrize("question", QUESTIONS)
def test_fixed_qa_answers(service: QAService, question: str):
    answer = service.answer(question)
    assert answer.status is not AnswerStatus.ERROR, answer.text
    assert answer.usable
    assert answer.intent
    assert answer.disclaimer


def test_symptom_answer_mentions_disease(service: QAService):
    answer = service.answer("咳嗽可能是什么疾病")
    assert answer.status is AnswerStatus.OK
    assert "健康问题" in answer.text


def test_no_eat_answer_mentions_food(service: QAService):
    answer = service.answer("高血压不能吃什么")
    assert answer.status is AnswerStatus.OK
    assert "避免" in answer.text


def test_classification_matches_intent(service: QAService):
    question, classification = service.classify("高血压有什么症状")
    assert question.entity(EntityLabel.DISEASE)
    assert classification.intent.value == "DISEASE_SYMPTOM"
