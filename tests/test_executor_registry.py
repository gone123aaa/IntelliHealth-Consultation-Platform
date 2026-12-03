"""执行器注册表：每个显式模式映射到各自实现，auto 不入表。"""

from __future__ import annotations

from contexts.medical_qa.application.executor.base import ExecContext, LegacyExecutor, UnavailableExecutor
from contexts.medical_qa.application.executor.rag_executor import RagExecutor
from contexts.medical_qa.application.executor.registry import build_executors
from contexts.medical_qa.domain.model import Answer, AnswerStatus
from contexts.medical_qa.domain.strategy.mode import EXPLICIT_MODES, Mode
from tests.test_rag_service import StubRetriever, make_hit


def fake_run(text: str) -> Answer:
    return Answer(text=f"echo:{text}", status=AnswerStatus.OK)


def make_rag():
    from contexts.medical_qa.application.rag_service import RagAnswerService

    return RagAnswerService(StubRetriever([make_hit()]), None)


def test_auto_is_not_registered():
    executors = build_executors(fake_run, rag=make_rag())
    assert Mode.AUTO not in executors
    assert set(executors) == set(EXPLICIT_MODES)


def test_rag_mode_maps_to_rag_executor():
    executors = build_executors(fake_run, rag=make_rag())
    assert isinstance(executors[Mode.RAG], RagExecutor)


def test_unimplemented_modes_still_share_legacy_executor():
    """未装配的实现共用过渡执行器；四模式全部装配后应各自独立。"""
    executors = build_executors(fake_run, rag=make_rag())
    legacy = executors[Mode.GRAPH]
    assert isinstance(legacy, LegacyExecutor)
    assert executors[Mode.HYBRID] is legacy
    assert executors[Mode.AGENT] is legacy


def test_all_installed_modes_are_distinct():
    """四个模式都装配后，注册表里不应再有共用的过渡执行器。"""

    class Stub:
        def run(self, ctx):
            return Answer(text="x", status=AnswerStatus.OK)

    graph, hybrid, agent = Stub(), Stub(), Stub()
    executors = build_executors(fake_run, rag=make_rag(), graph=graph, hybrid=hybrid, agent=agent)
    assert executors[Mode.GRAPH] is graph
    assert executors[Mode.HYBRID] is hybrid
    assert executors[Mode.AGENT] is agent
    assert not any(isinstance(executor, LegacyExecutor) for executor in executors.values())


def test_missing_rag_falls_back_to_unavailable_executor():
    executors = build_executors(fake_run, rag=None)
    executor = executors[Mode.RAG]
    assert isinstance(executor, UnavailableExecutor)
    answer = executor.run(ExecContext(text="q", mode=Mode.RAG))
    assert answer.status is AnswerStatus.ERROR
    assert "未装配" in answer.text
