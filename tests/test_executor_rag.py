"""P1：rag 模式独立化。

验收点：
- 模式 rag 完全跳过实体链接（不依赖 Neo4j 实体目录）。
- 证据只有 document，路由为 rag。
- 无召回 → insufficient；生成组件不可用 → degraded 摘录。
- 依赖未装配 → 明确 error，不跨模式替代。
"""

from __future__ import annotations

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.rag_executor import RagExecutor
from contexts.medical_qa.application.qa_service import QAService
from contexts.medical_qa.application.rag_service import RagAnswerService
from contexts.medical_qa.domain.errors import GraphUnavailableError
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.model import AnswerStatus, EvidenceKind, Route
from contexts.medical_qa.domain.strategy.mode import Mode
from tests.fake_ports import FakeLLM, FakeGraph
from tests.test_rag_service import StubRetriever, make_hit


class SpyLinker:
    """记录调用次数的实体链接器。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def link(self, text: str) -> list:
        self.calls.append(text)
        return []


class RaisingLinker:
    """模拟 Neo4j 不可用时的实体目录加载失败。"""

    def link(self, text: str) -> list:
        raise GraphUnavailableError("neo4j://host refused")


def make_rag(hits=None, llm=None) -> RagAnswerService:
    return RagAnswerService(StubRetriever(hits if hits is not None else [make_hit()]), llm or FakeLLM())


def make_service(*, linker=None, rag=None, graph=None) -> QAService:
    return QAService(
        linker=linker or SpyLinker(),
        classifier=IntentClassifier(),
        graph=graph or FakeGraph(rows=({"name": "头痛"},), columns=("name",)),
        rag=rag,
        graph_limit=20,
    )


def test_rag_mode_skips_entity_linking():
    linker = SpyLinker()
    service = make_service(linker=linker, rag=make_rag())
    answer = service.answer("高血压有什么症状", mode="rag")
    assert linker.calls == []
    assert answer.mode == "rag"
    assert answer.route is Route.RAG


def test_rag_mode_returns_document_evidence_only():
    service = make_service(rag=make_rag())
    answer = service.answer("高血压怎么控制", mode="rag")
    assert answer.status is AnswerStatus.OK
    assert answer.evidence
    assert {item.kind for item in answer.evidence} == {EvidenceKind.DOCUMENT}
    assert answer.route is Route.RAG


def test_rag_mode_empty_recall_is_insufficient():
    service = make_service(rag=make_rag(hits=[]))
    answer = service.answer("某个资料里没有的问题", mode="rag")
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.evidence == ()
    assert answer.mode == "rag"


def test_rag_mode_degrades_when_llm_unavailable():
    service = make_service(rag=make_rag(llm=FakeLLM(available=False)))
    answer = service.answer("高血压怎么控制", mode="rag")
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.degraded is True
    assert "摘录" in answer.text


def test_rag_mode_records_stage_timings():
    service = make_service(rag=make_rag())
    answer = service.answer("高血压怎么控制", mode="rag")
    # 生成与护栏是两次独立的模型调用，必须分开计时（否则看不出慢在哪一段）
    assert {"retrieve", "generate", "guard", "compose"} <= set(answer.timings)
    assert all(value >= 0 for value in answer.timings.values())


def test_rag_mode_unavailable_is_explicit_error():
    # 未装配 rag 用例：必须明确报不可用，不能悄悄改成图谱回答
    service = make_service(rag=None)
    answer = service.answer("高血压有什么症状", mode="rag")
    assert answer.status is AnswerStatus.ERROR
    assert "未装配" in answer.text
    assert answer.evidence == ()


def test_rag_mode_survives_dead_neo4j():
    """R1 的正面证据：Neo4j 挂掉时 auto 降级，rag 模式照常作答。"""
    service = make_service(linker=RaisingLinker(), rag=make_rag())

    degraded = service.answer("高血压有什么症状")
    assert degraded.status is AnswerStatus.DEGRADED

    isolated = service.answer("高血压有什么症状", mode="rag")
    assert isolated.status is AnswerStatus.OK
    assert isolated.evidence


def test_rag_executor_stamps_mode():
    executor = RagExecutor(make_rag())
    answer = executor.run(ExecContext(text="高血压怎么控制", mode=Mode.RAG))
    assert answer.mode == "rag"
