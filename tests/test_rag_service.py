from __future__ import annotations

from contexts.medical_qa.application.rag_service import RagAnswerService
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.model import AnswerStatus, DocumentChunk, DocumentHit, Route
from contexts.medical_qa.domain.rag.retriever import RetrievalResult
from tests.fake_ports import FakeLLM


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries: list[str] = []

    def search(self, query: str, *, top_k: int | None = None):
        self.queries.append(query)
        return self.hits[: top_k or len(self.hits)]


def make_hit(chunk_id: str = "c1", text: str | None = None, page: int = 2) -> DocumentHit:
    return DocumentHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            text=text or "高血压患者应限制食盐摄入，每日不超过五克，并保持规律运动。",
            source="doc.pdf",
            page=page,
            title="高血压管理",
        ),
        score=0.8,
        retriever="fused",
    )


# --- fact guardrail（按指导 §13.1：第二次模型调用核查） ---


class VerdictLLM(FakeLLM):
    """按系统提示词分流：事实核查返回给定 JSON，其余返回正文。"""

    def __init__(self, answer: str, verdict: str, **kwargs) -> None:
        super().__init__(answer, **kwargs)
        self.verdict = verdict

    def complete(self, system, user, *, temperature=None, timeout_s=None):
        if "事实核查" in system:
            self.prompts.append((system, user))
            return self.verdict
        return super().complete(system, user, temperature=temperature, timeout_s=timeout_s)


GROUNDED = '{"grounded": true, "unsupported": [], "reason": "都有依据"}'
UNGROUNDED = '{"grounded": false, "unsupported": ["可以手术根治"], "reason": "资料未提"}'
EMPTY = '{"grounded": true, "unsupported": [], "reason": "无上下文"}'


def test_grounded_answer_has_no_note():
    guardrail = FactGuardrail(VerdictLLM("正文", GROUNDED))
    report = guardrail.check("高血压患者应限制食盐摄入。", "高血压患者应限制食盐摄入，并保持规律运动。")
    assert report.grounded is True
    assert report.note is None


def test_fabricated_sentence_is_flagged():
    guardrail = FactGuardrail(VerdictLLM("正文", UNGROUNDED))
    report = guardrail.check("高血压可以通过手术彻底根治。", "高血压患者应限制食盐摄入。")
    assert report.grounded is False
    assert report.unsupported == ("可以手术根治",)
    assert report.note


def test_empty_context_passes_without_calling_model():
    llm = VerdictLLM("正文", EMPTY)
    report = FactGuardrail(llm).check("任意回答内容。", "")
    # 没有参考资料就无从核查：按指导降级为放行，且不该再调一次模型
    assert report.grounded is True
    assert report.note is None
    assert llm.prompts == []


def test_unsupported_list_wins_even_when_grounded_true():
    # 模型自相矛盾：结论写 true，却列了具体没依据的句子 → 仍然拦
    guardrail = FactGuardrail(
        VerdictLLM("正文", '{"grounded": true, "unsupported": ["可以手术根治"], "reason": "?"}')
    )
    report = guardrail.check("高血压可以手术根治。", "高血压患者应限制食盐摄入。")
    assert report.blocked is True
    assert report.unsupported == ("可以手术根治",)


def test_bare_false_verdict_blocks_without_list():
    # 模型只改了布尔、没列句子 → 也要拦，否则等于放过一次「没依据」的结论
    guardrail = FactGuardrail(VerdictLLM("正文", '{"grounded": false, "unsupported": []}'))
    report = guardrail.check("高血压可以手术根治。", "高血压患者应限制食盐摄入。")
    assert report.blocked is True
    assert report.unsupported == ()
    assert "已不予展示" in report.block_text


# --- rag service ---
def test_rag_with_llm_returns_cited_answer():
    llm = FakeLLM("高血压患者需要限制食盐摄入，每日不超过五克[1]。同时应保持规律运动[1]。")
    service = RagAnswerService(StubRetriever([make_hit()]), llm, top_k=4)
    answer = service.answer("高血压平时要注意什么")
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.RAG
    assert "[1]" in answer.text
    assert answer.evidence[0].kind.value == "document"
    assert "第2页" in answer.evidence[0].detail


def test_rag_without_hits_is_insufficient():
    answer = RagAnswerService(StubRetriever([]), FakeLLM("x")).answer("未知问题")
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert "没有找到" in answer.text


def test_rag_falls_back_to_extractive_when_llm_unavailable():
    service = RagAnswerService(StubRetriever([make_hit()]), FakeLLM("x", available=False))
    answer = service.answer("高血压饮食注意什么")
    assert answer.status is AnswerStatus.DEGRADED
    assert "[1]" in answer.text
    assert "资料原文摘录" in answer.text


def test_rag_degrades_when_llm_raises():
    service = RagAnswerService(StubRetriever([make_hit()]), FakeLLM(raises=RuntimeError("500")))
    answer = service.answer("高血压饮食注意什么")
    assert answer.status is AnswerStatus.DEGRADED
    assert "500" not in answer.text


def test_rag_blocks_answer_when_guardrail_finds_fabrication():
    llm = VerdictLLM(
        "高血压需要长期服用进口特效药才能控制，并且可以完全治愈[1]。", UNGROUNDED
    )
    service = RagAnswerService(StubRetriever([make_hit()]), llm)
    answer = service.answer("高血压能治好吗")
    # 拦截：模型答案与资料摘录都不展示，正文只有一句说明
    assert answer.blocked is True
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert "已不予展示" in answer.text
    # 被拦的句子不进正文（只进日志与 disputed 字段），否则等于把错误断言又展示一次
    assert "可以手术根治" not in answer.text
    assert "进口特效药" not in answer.text
    assert "资料原文" not in answer.text
    assert answer.disputed == ("可以手术根治",)
    # 拦截后不给文献证据：底下挂着依据、上面写着「已不予展示」是自相矛盾
    assert answer.evidence == ()


def test_rag_extractive_answer_skips_guardrail():
    # 正文是资料原文摘录（生成失败），没有编造的可能，不该再花一次模型调用去核
    llm = FakeLLM(raises=RuntimeError("500"))
    service = RagAnswerService(StubRetriever([make_hit()]), llm)
    answer = service.answer("高血压饮食注意什么")
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.blocked is False
    assert llm.prompts, "生成阶段应该调用过模型"
    assert [prompt for prompt in llm.prompts if "事实核查" in prompt[0]] == []


def test_rag_reports_when_guardrail_itself_fails():
    class BrokenVerdictLLM(VerdictLLM):
        def complete(self, system, user, *, temperature=None, timeout_s=None):
            if "事实核查" in system:
                raise RuntimeError("timeout")
            return super().complete(system, user, temperature=temperature, timeout_s=timeout_s)

    llm = BrokenVerdictLLM("高血压患者应限制食盐摄入[1]。", "{}")
    service = RagAnswerService(StubRetriever([make_hit()]), llm)
    answer = service.answer("高血压平时要注意什么")
    # 核查失败按放行处理，但不能静默
    assert answer.blocked is False
    assert answer.status is AnswerStatus.OK
    assert "本次未完成回答依据核对" in answer.text


def test_rag_removes_citations_without_documents():
    llm = FakeLLM("高血压患者应限制食盐摄入[1]，并保持规律运动[5]。")
    service = RagAnswerService(StubRetriever([make_hit()]), llm)
    answer = service.answer("高血压平时要注意什么")
    assert "[1]" in answer.text
    assert "[5]" not in answer.text
    assert "已移除 1 处无效的文献引用标注" in answer.text


def test_evidence_covers_cited_index_beyond_limit():
    hits = [make_hit(chunk_id=f"c{i}", page=i) for i in range(1, 4)]
    llm = FakeLLM("高血压患者应限制食盐摄入，并保持规律运动[2]。")
    service = RagAnswerService(StubRetriever(hits), llm, evidence_limit=1)
    answer = service.answer("高血压平时要注意什么")
    assert len(answer.evidence) == 2
    assert "[2]" in answer.evidence[1].detail


# --- 12.2 检索故障不能被说成「没有资料」---


class ReportedRetriever:
    """带故障报告的检索器，用来模拟单路/双路失败。"""

    def __init__(self, hits=(), failed=()):
        self.hits = tuple(hits)
        self.failed = tuple(failed)

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        return RetrievalResult(hits=self.hits, failed=self.failed)

    def search(self, query: str, *, top_k: int | None = None):
        return list(self.hits)


def test_retrieval_fully_down_is_error_not_insufficient():
    service = RagAnswerService(ReportedRetriever(failed=("dense", "sparse")), FakeLLM("x"))
    answer = service.answer("高血压平时要注意什么")
    assert answer.status is AnswerStatus.ERROR
    assert answer.degraded is True
    assert "没有找到" not in answer.text
    assert "暂时不可用" in answer.text
    assert "向量检索与关键词检索均不可用" in answer.notes


def test_single_channel_failure_keeps_answer_but_marks_degraded():
    service = RagAnswerService(ReportedRetriever([make_hit()], failed=("sparse",)), FakeLLM("高血压需限盐[1]。"))
    answer = service.answer("高血压平时要注意什么")
    assert answer.status is AnswerStatus.OK
    assert answer.degraded is True
    assert "关键词检索不可用，已降级为向量检索" in answer.text


# --- 12.5 依据检查失败不得阻断问答 ---


def test_grounding_check_crash_does_not_block(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("checker exploded")

    monkeypatch.setattr(FactGuardrail, "check", boom)
    service = RagAnswerService(StubRetriever([make_hit()]), FakeLLM("高血压患者应限制食盐[1]。"))
    answer = service.answer("高血压平时要注意什么")
    assert answer.status is AnswerStatus.OK
    assert "高血压患者应限制食盐" in answer.text
    assert "本次未能完成回答依据核对" in answer.text
    # 不得因为检查没跑完就声称已核实
    assert "已核实" not in answer.text
    assert "checker exploded" not in answer.text



# --- small-to-big 邻块扩展 ---
from contexts.medical_qa.domain.rag.prompt import build_user_prompt


def _neighbor() -> DocumentChunk:
    return DocumentChunk(
        chunk_id="c0", text="相邻块内容：每日食盐不超过五克。", source="doc.pdf", page=1, title="高血压管理"
    )


def test_build_user_prompt_with_neighbors():
    hit = make_hit("c1")
    prompt = build_user_prompt("怎么限盐", [hit], neighbors={"c1": [_neighbor()]})
    assert "相邻段落（第1页）" in prompt
    assert "相邻块内容" in prompt


def test_rag_prompt_includes_neighbors_and_keeps_evidence():
    llm = FakeLLM("限制食盐[1]。")
    service = RagAnswerService(StubRetriever([make_hit("c1")]), llm, neighbor_lookup=lambda cid: [_neighbor()])
    answer = service.answer("怎么限盐")
    assert "相邻块内容" in llm.prompts[0][1]
    assert "第2页" in answer.evidence[0].detail


def test_neighbor_equal_to_hit_is_skipped():
    hit1, hit2 = make_hit("c1"), make_hit("c2")
    dup1 = DocumentChunk(chunk_id="c1", text="邻居1", source="doc.pdf", page=1)
    dup2 = DocumentChunk(chunk_id="c2", text="邻居2", source="doc.pdf", page=1)
    llm = FakeLLM("回答[1]。")
    service = RagAnswerService(
        StubRetriever([hit1, hit2]), llm, neighbor_lookup=lambda cid: [dup1, dup2]
    )
    service.answer("问题")
    assert "相邻段落" not in llm.prompts[0][1]


def test_neighbor_lookup_failure_is_ignored():
    def boom(chunk_id: str):
        raise RuntimeError("boom")

    llm = FakeLLM("回答[1]。")
    service = RagAnswerService(StubRetriever([make_hit()]), llm, neighbor_lookup=boom)
    answer = service.answer("问题")
    assert answer.status is AnswerStatus.OK


def test_guardrail_context_includes_neighbors():
    class SpyGuardrail:
        def __init__(self):
            self.contexts: list[str] = []

        def check(self, text, context):
            self.contexts.append(context)

            class Report:
                failed_to_check = False
                failure_note = None
                blocked = False

            return Report()

    spy = SpyGuardrail()
    llm = FakeLLM("回答[1]。")
    service = RagAnswerService(
        StubRetriever([make_hit("c1")]), llm, guardrail=spy, neighbor_lookup=lambda cid: [_neighbor()]
    )
    answer = service.answer("问题")
    assert answer.status is AnswerStatus.OK
    assert len(spy.contexts) == 1
    assert "相邻块内容" in spy.contexts[0]
