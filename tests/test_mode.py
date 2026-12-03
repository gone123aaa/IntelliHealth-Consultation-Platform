"""四模式 P0：模式解析、分发、契约字段与缓存隔离。

P0 的验收目标是「引入 mode 之后，auto 行为与引入之前完全一致」，
同时把契约字段（mode / timings / notes / trace / evidence.stage）接通。
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from contexts.medical_qa.application.executor.base import Budget, ExecContext, LegacyExecutor
from contexts.medical_qa.application.qa_service import QAService, cache_key
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    Evidence,
    EvidenceKind,
    Route,
    ToolCall,
)
from contexts.medical_qa.domain.strategy.mode import EXPLICIT_MODES, MODE_LABELS_CN, Mode, parse_mode
from contexts.medical_qa.infrastructure.cache import TtlCache
from contexts.medical_qa.interfaces.api import create_app
from contexts.medical_qa.interfaces.container import Container
from tests.fake_ports import FakeGraph, make_linker
from tests.fakes import FakeHealthChecker, FakeQA, make_settings

# --- 模式解析 ---


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, Mode.AUTO),
        ("auto", Mode.AUTO),
        ("rag", Mode.RAG),
        (" RAG ", Mode.RAG),
        ("Graph", Mode.GRAPH),
        ("hybrid", Mode.HYBRID),
        ("agent", Mode.AGENT),
        (Mode.AGENT, Mode.AGENT),
    ],
)
def test_parse_mode_accepts_known_values(value, expected):
    assert parse_mode(value) is expected


def test_parse_mode_rejects_unknown_value():
    with pytest.raises(ValueError):
        parse_mode("knowledge")


def test_explicit_modes_exclude_auto():
    assert Mode.AUTO not in EXPLICIT_MODES
    assert {mode.value for mode in EXPLICIT_MODES} == {"rag", "graph", "hybrid", "agent"}


def test_every_mode_has_chinese_label():
    assert set(MODE_LABELS_CN) == {mode.value for mode in Mode}


# --- 用例层分发 ---


def make_service(graph=None, **kwargs) -> QAService:
    return QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph or FakeGraph(rows=({"name": "头痛"},), columns=("name",)),
        graph_limit=20,
        **kwargs,
    )


def test_auto_is_default_and_reports_mode():
    answer = make_service().answer("高血压有什么症状")
    assert answer.mode == "auto"
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.GRAPH


def test_explicit_mode_without_executor_falls_back_to_legacy():
    # 未装配任何执行器的服务（大多数单测的构造方式）应退回过渡执行器，
    # 保证 mode 参数不会把原有调用方打断；装配真实执行器后这条不再成立。
    answer = make_service().answer("高血压有什么症状", mode="graph")
    assert answer.mode == "graph"
    assert answer.status is AnswerStatus.OK


def test_invalid_mode_returns_error_answer():
    answer = make_service().answer("高血压有什么症状", mode="knowledge")
    assert answer.status is AnswerStatus.ERROR
    assert "模式" in answer.text


def test_cache_key_separates_modes():
    assert cache_key(Mode.AUTO, "高血压") == "auto::高血压"
    assert cache_key(Mode.RAG, "高血压") != cache_key(Mode.AUTO, "高血压")


def test_cache_does_not_leak_between_modes():
    cache = TtlCache(ttl_s=60, maxsize=8)
    service = make_service(cache=cache)
    first = service.answer("高血压有什么症状", mode="graph")
    second = service.answer("高血压有什么症状", mode="graph")
    other = service.answer("高血压有什么症状", mode="hybrid")
    assert first.cached is False
    assert second.cached is True
    # 换模式必须重新计算，不能命中另一模式的缓存
    assert other.cached is False
    assert len(cache) == 2


def test_cache_hit_returns_no_stage_timings():
    """契约 2.6：命中缓存时 timings 必须为空，前端据此决定不画耗时条。"""
    cache = TtlCache(ttl_s=60, maxsize=8)
    service = make_service(cache=cache)
    first = service.answer("高血压有什么症状", mode="graph")
    second = service.answer("高血压有什么症状", mode="graph")
    assert first.cached is False
    assert second.cached is True
    assert dict(second.timings) == {}


# --- 执行器与预算 ---


def test_legacy_executor_copies_answer_and_sets_mode():
    def run(text: str) -> Answer:
        return Answer(text=f"echo:{text}", status=AnswerStatus.OK, route=Route.GRAPH)

    executor = LegacyExecutor(run)
    ctx = ExecContext(text="问题", mode=Mode.HYBRID)
    answer = executor.run(ctx)
    assert answer.text == "echo:问题"
    assert answer.mode == "hybrid"


def test_budget_expires():
    budget = Budget.after(0.0)
    assert budget.expired() is True
    assert Budget.after(30).expired() is False
    assert Budget.after(30).remaining_s() > 0


def test_budget_defaults():
    budget = Budget(deadline=time.monotonic() + 5)
    assert budget.max_graph_hops == 4
    assert budget.max_doc_calls == 2
    assert budget.max_llm_calls == 3


# --- 接口层契约 ---


def make_client(qa) -> TestClient:
    client = TestClient(
        create_app(
            Container(settings=make_settings(), health=FakeHealthChecker(), qa=qa, reindex=None)
        )
    )
    # 问答接口现在要求登录，这里用测试账号建好会话
    client.post("/v1/auth/login", json={"username": "consultant", "password": "pw-user"})
    return client


def test_api_passes_mode_to_service():
    qa = FakeQA()
    body = make_client(qa).post("/v1/chat", json={"question": "高血压", "mode": "rag"}).json()
    assert qa.modes == ["rag"]
    assert body["meta"]["mode"] == "rag"


def test_api_defaults_to_auto():
    qa = FakeQA()
    body = make_client(qa).post("/v1/chat", json={"question": "高血压"}).json()
    assert qa.modes == ["auto"]
    assert body["meta"]["mode"] == "auto"


def test_api_rejects_unknown_mode_with_422():
    response = make_client(FakeQA()).post(
        "/v1/chat", json={"question": "高血压", "mode": "knowledge"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_api_maps_new_meta_fields():
    answer = Answer(
        text="答案",
        status=AnswerStatus.OK,
        intent="DISEASE_SYMPTOM",
        route=Route.HYBRID,
        evidence=(
            Evidence(kind=EvidenceKind.GRAPH, title="高血压", detail="疾病"),
            Evidence(kind=EvidenceKind.DOCUMENT, title="指南", detail="[1] 第2页", source="a.pdf"),
        ),
        mode="hybrid",
        timings={"graph": 88, "retrieve": 340},
        notes=("未检索到相关文献",),
        trace=(ToolCall(tool="doc_search", args={"query": "高血压"}, ms=120, ok=True),),
    )
    body = make_client(FakeQA(answer)).post("/v1/chat", json={"question": "高血压"}).json()

    meta = body["meta"]
    assert meta["mode"] == "hybrid"
    assert meta["route"] == "hybrid"
    assert meta["timings"] == {"graph": 88, "retrieve": 340}
    assert meta["notes"] == ["未检索到相关文献"]
    assert meta["agent_trace"][0]["tool"] == "doc_search"

    stages = [item["stage"] for item in body["evidence"]]
    assert stages == ["graph", "rag"]


# --- auto 的 v1 路由表 ---


class _FixedClassifier:
    def __init__(self, classification):
        self.classification = classification

    def classify(self, question):
        return self.classification

    def guard(self, text):
        return None


def _hybrid_spy():
    class Spy:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, ctx):
            self.calls += 1
            return Answer(
                text="双路答案",
                status=AnswerStatus.OK,
                route=Route.HYBRID,
                mode=ctx.mode.value,
            )

    return Spy()


def test_auto_v1_routes_document_question_to_hybrid():
    from contexts.medical_qa.domain.intent.classifier import Classification
    from contexts.medical_qa.domain.intent.taxonomy import Intent

    spy = _hybrid_spy()
    service = QAService(
        linker=make_linker(),
        classifier=_FixedClassifier(
            Classification(Intent.DISEASE_DRUG, 0.9, signals={"needs_document": True})
        ),
        graph=FakeGraph(rows=({"name": "头痛"},), columns=("name",)),
        hybrid_executor=spy,
        auto_strategy="v1",
    )
    answer = service.answer("高血压吃什么药，有什么注意事项")
    assert spy.calls == 1
    assert answer.text == "双路答案"
    # 请求模式是 auto，答案的 mode 也应回显 auto
    assert answer.mode == "auto"


def test_auto_v0_does_not_use_hybrid_executor():
    from contexts.medical_qa.domain.intent.classifier import Classification
    from contexts.medical_qa.domain.intent.taxonomy import Intent

    spy = _hybrid_spy()
    service = QAService(
        linker=make_linker(),
        classifier=_FixedClassifier(
            Classification(Intent.DISEASE_DRUG, 0.9, signals={"needs_document": True})
        ),
        graph=FakeGraph(rows=({"name": "硝苯地平"},), columns=("name",)),
        hybrid_executor=spy,
        auto_strategy="v0",
    )
    service.answer("高血压吃什么药，有什么注意事项")
    assert spy.calls == 0
