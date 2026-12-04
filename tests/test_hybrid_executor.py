"""P3：hybrid 模式（图谱段 + 文献段 + 融合）。

验收点：
- 两段都命中 → 双段证据、route=hybrid。
- 图谱段故障 → 退单路 RAG（唯一允许的跨路降级），degraded。
- 文献为空 → 只用图谱事实，route 仍是 hybrid。
- 两段都空 → insufficient。
- 第二段 query 真的被图谱实体扩展过。
"""

from __future__ import annotations

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import GraphSegment
from contexts.medical_qa.application.executor.hybrid_executor import (
    INSUFFICIENT_TEXT,
    HybridExecutor,
)
from contexts.medical_qa.domain.model import (
    AnswerStatus,
    DocumentChunk,
    DocumentHit,
    Evidence,
    EvidenceKind,
    Route,
)
from contexts.medical_qa.domain.rag.retriever import RetrievalResult
from contexts.medical_qa.domain.strategy.mode import Mode
from tests.fake_ports import FakeLLM

HEAD = ("name",)


def make_hit(chunk_id: str = "c1", text: str | None = None) -> DocumentHit:
    return DocumentHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            text=text or "高血压患者应限制食盐摄入，每日不超过五克，并保持规律运动。",
            source="doc.pdf",
            page=3,
            title="高血压管理",
        ),
        score=0.8,
        retriever="fused",
    )


class StubSegmenter:
    def __init__(self, segment: GraphSegment) -> None:
        self.segment = segment
        self.calls = 0

    def collect(self, ctx: ExecContext) -> GraphSegment:
        self.calls += 1
        return self.segment


class StubRetriever:
    def __init__(self, hits) -> None:
        self.hits = list(hits)
        self.queries: list[str] = []

    def search(self, query: str, *, top_k: int | None = None):
        self.queries.append(query)
        return self.hits[: top_k or len(self.hits)]


GOOD_SEGMENT = GraphSegment(
    text="高血压的常见症状包括：头痛、头晕。",
    evidence=(Evidence(kind=EvidenceKind.GRAPH, title="高血压", detail="疾病-症状"),),
    timings={"link": 1, "graph": 5},
    status=AnswerStatus.OK,
    intent="DISEASE_SYMPTOM",
)

EMPTY_SEGMENT = GraphSegment(
    text="知识图谱中没有找到与该问题直接相关的信息。",
    status=AnswerStatus.INSUFFICIENT,
    intent="OPEN_QUESTION",
)

FAILED_SEGMENT = GraphSegment(
    text="知识图谱暂时不可用，请稍后再试。",
    status=AnswerStatus.ERROR,
    notes=("知识图谱查询失败",),
    failed=True,
)


def ctx(text: str = "高血压有什么症状，平时要注意什么") -> ExecContext:
    return ExecContext(text=text, mode=Mode.HYBRID)


def make_executor(segment, hits=None, llm=None, **kwargs) -> HybridExecutor:
    return HybridExecutor(
        StubSegmenter(segment),
        StubRetriever(hits if hits is not None else [make_hit()]),
        llm if llm is not None else FakeLLM(reply="高血压常见头痛、头晕，日常需限盐。[1]"),
        **kwargs,
    )


# --- 正常路径 ---


def test_both_stages_produce_two_kind_evidence():
    answer = make_executor(GOOD_SEGMENT).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.HYBRID
    assert answer.mode == "hybrid"
    kinds = [item.kind for item in answer.evidence]
    assert kinds.count(EvidenceKind.GRAPH) == 1
    assert kinds.count(EvidenceKind.DOCUMENT) >= 1


def test_intent_is_inherited_from_graph_segment():
    # auto 切到 v1 后 hybrid 成为默认路径之一，intent 缺失会直接让 meta.intent 变 null
    answer = make_executor(GOOD_SEGMENT).run(ctx())
    assert answer.intent == "DISEASE_SYMPTOM"


def test_intent_is_kept_when_degraded_to_insufficient():
    answer = make_executor(EMPTY_SEGMENT, hits=[]).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.intent == "OPEN_QUESTION"


# --- 检索故障与依据检查（需求 12.2 / 12.5）---


class ReportedRetriever:
    """带故障报告的检索器。"""

    def __init__(self, hits=(), failed=()):
        self.hits = tuple(hits)
        self.failed = tuple(failed)

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        return RetrievalResult(hits=self.hits, failed=self.failed)

    def search(self, query: str, *, top_k: int | None = None):
        return list(self.hits)


def make_reported(segment, retriever) -> HybridExecutor:
    return HybridExecutor(StubSegmenter(segment), retriever, FakeLLM(reply="高血压需限盐。[1]"))


def test_doc_channel_failure_is_reported_and_marked_degraded():
    executor = make_reported(GOOD_SEGMENT, ReportedRetriever([make_hit()], failed=("sparse",)))
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.degraded is True
    assert any("关键词检索不可用" in note for note in answer.notes)


def test_both_sources_down_is_error_not_insufficient():
    executor = make_reported(FAILED_SEGMENT, ReportedRetriever(failed=("dense", "sparse")))
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.ERROR
    assert "暂时都不可用" in answer.text
    assert answer.degraded is True


def test_graph_failed_but_docs_ok_stays_usable():
    executor = make_reported(FAILED_SEGMENT, ReportedRetriever([make_hit()]))
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.degraded is True
    assert any("知识图谱不可用" in note for note in answer.notes)


def test_grounding_check_crash_does_not_block_fusion(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("checker exploded")

    from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail

    monkeypatch.setattr(FactGuardrail, "check", boom)
    executor = make_reported(GOOD_SEGMENT, ReportedRetriever([make_hit()]))
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert any("本次未能完成回答依据核对" in note for note in answer.notes)
    assert "已核实" not in answer.text



def test_document_evidence_is_numbered_from_one():
    answer = make_executor(GOOD_SEGMENT).run(ctx())
    docs = [item for item in answer.evidence if item.kind is EvidenceKind.DOCUMENT]
    assert docs[0].detail.startswith("[1]")


def test_second_query_is_expanded_by_graph_terms():
    retriever = StubRetriever([make_hit()])
    segmenter = StubSegmenter(GOOD_SEGMENT)
    HybridExecutor(segmenter, retriever, FakeLLM(reply="答案 [1]")).run(ctx())
    query = retriever.queries[0]
    assert "高血压有什么症状" in query
    assert "头痛" in query or "头晕" in query


def test_fusion_prompt_marks_sections():
    llm = FakeLLM(reply="答案 [1]")
    make_executor(GOOD_SEGMENT, llm=llm).run(ctx())
    _, user_prompt = llm.prompts[0]
    assert "【图谱事实】" in user_prompt
    assert "【文献摘录】" in user_prompt


def test_timings_include_both_stages():
    answer = make_executor(GOOD_SEGMENT).run(ctx())
    assert "graph" in answer.timings
    assert "retrieve" in answer.timings


# --- 单路与降级 ---


def test_graph_failure_degrades_to_rag():
    answer = make_executor(FAILED_SEGMENT).run(ctx())
    assert answer.route is Route.RAG
    assert answer.degraded is True
    assert any("图谱不可用" in note for note in answer.notes)
    assert {item.kind for item in answer.evidence} == {EvidenceKind.DOCUMENT}


def test_no_documents_uses_graph_only():
    answer = make_executor(GOOD_SEGMENT, hits=[]).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.HYBRID
    assert any("未检索到相关文献" in note for note in answer.notes)
    assert {item.kind for item in answer.evidence} == {EvidenceKind.GRAPH}


def test_both_stages_empty_is_insufficient():
    answer = make_executor(EMPTY_SEGMENT, hits=[]).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.text == INSUFFICIENT_TEXT


def test_empty_graph_falls_back_to_rag_route():
    answer = make_executor(EMPTY_SEGMENT).run(ctx())
    assert answer.route is Route.RAG
    assert any("未从图谱命中" in note for note in answer.notes)


def test_llm_unavailable_degrades_to_extract():
    answer = make_executor(GOOD_SEGMENT, llm=FakeLLM(available=False)).run(ctx())
    assert answer.status is AnswerStatus.DEGRADED
    assert "相关文献资料" in answer.text
    assert any("摘录" in note for note in answer.notes)


def test_out_of_range_citation_is_removed():
    answer = make_executor(GOOD_SEGMENT, llm=FakeLLM(reply="只有一条文献 [9]")).run(ctx())
    assert "[9]" not in answer.text
    assert any("无效的文献引用" in note for note in answer.notes)


# --- 事实护栏拦截：文献部分不展示，图谱事实仍然给 ---


class VerdictLLM(FakeLLM):
    """事实核查调用返回给定 JSON，其余调用返回正文。"""

    def __init__(self, reply: str, verdict: str) -> None:
        super().__init__(reply=reply)
        self.verdict = verdict

    def complete(self, system, user, *, temperature=None, timeout_s=None):
        if "事实核查" in system:
            self.prompts.append((system, user))
            return self.verdict
        return super().complete(system, user, temperature=temperature, timeout_s=timeout_s)


UNGROUNDED = '{"grounded": false, "unsupported": ["高血压可手术根治"], "reason": "资料未提"}'


def test_blocked_document_part_keeps_graph_facts():
    llm = VerdictLLM("高血压常见头痛、头晕，且可手术根治。[1]", UNGROUNDED)
    answer = make_executor(GOOD_SEGMENT, llm=llm).run(ctx())
    # 图谱事实是结构化数据、有出处，仍然给；文献综合部分不予展示
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.blocked is True
    assert "头痛" in answer.text
    assert "手术根治" not in answer.text
    assert any("文献部分" in note for note in answer.notes)
    assert {item.kind for item in answer.evidence} == {EvidenceKind.GRAPH, EvidenceKind.DOCUMENT}


def test_blocked_without_graph_facts_is_insufficient():
    llm = VerdictLLM("高血压常见头痛、头晕，且可手术根治。[1]", UNGROUNDED)
    answer = make_executor(EMPTY_SEGMENT, llm=llm).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.blocked is True
    assert "已不予展示" in answer.text
    # 被拦的句子只会以「引号证据」的形式出现一次，模型原文不展示
    assert answer.text.count("手术根治") == 1
    assert "「高血压可手术根治」" in answer.text
    assert "头痛、头晕" not in answer.text
