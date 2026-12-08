"""hybrid 模式的执行器：图谱 + 文献两段式。

职责：
- 第 1 段：复用 `GraphExecutor.collect()` 取图谱事实（不摘要，字典即事实原文）。
- 第 2 段：用「原问题 + 图谱实体/列表项」扩展检索 query，再召回文献。
- 第 3 段：把事实与文献分区喂给模型综合，引用只编号文献，证据按 stage 分段。

主要定义：
- 常量：INSUFFICIENT_TEXT / EXTRACT_NOTE。
- 协议：RetrieverLike。
- 类：HybridExecutor。

失败语义（第 6 节）：图谱故障可退化为单路 RAG（唯一允许的跨路降级），
文献为空则只用图谱事实，两段都空才是 insufficient。
"""

from __future__ import annotations

import logging
import time
from typing import Protocol, Sequence

from contexts.medical_qa.application.context import transcript
from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import GraphSegment, SegmenterLike
from contexts.medical_qa.domain.errors import DomainError
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail, GuardrailVerdict
from contexts.medical_qa.domain.guardrail.filter import filter_unsupported, note_for
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    DocumentHit,
    Evidence,
    EvidenceKind,
    Route,
)
from contexts.medical_qa.domain.ports import LLMPort
from contexts.medical_qa.domain.rag.citation import cited_indices, sanitize_citations
from contexts.medical_qa.domain.rag.retriever import (
    RetrievalResult,
    degradation_notes,
    retrieve_detailed,
)
from contexts.medical_qa.domain.strategy.fusion import (
    FUSION_SYSTEM,
    build_followup_query,
    build_fusion_prompt,
    entity_terms,
)

logger = logging.getLogger(__name__)

INSUFFICIENT_TEXT = (
    "图谱与文献都没有找到与该问题直接相关的内容。"
    "本平台的资料是中文医学期刊文献（临床研究、指南解读与基础实验研究），"
    "不含药品说明书、中药方剂与药典资料。"
)
BOTH_DOWN_TEXT = "知识图谱与资料检索暂时都不可用，请稍后再试。"


class RetrieverLike(Protocol):
    """检索器的结构化协议，便于测试注入假实现。"""

    def search(self, query: str, *, top_k: int | None = None) -> list[DocumentHit]:
        """执行检索。"""
        ...


class HybridExecutor:
    """图谱 + 文献双路执行器。

    Attributes:
        _segmenter: 图谱段提供者（通常是 `GraphExecutor`）。
        _retriever: 文献检索器。
        _llm: 大模型端口。
        _doc_top_k: 文献召回条数。
        _evidence_limit: 至少返回的文献证据条数。
    """

    def __init__(
        self,
        segmenter: SegmenterLike,
        retriever: RetrieverLike,
        llm: LLMPort | None,
        *,
        doc_top_k: int = 6,
        evidence_limit: int = 3,
        guardrail: FactGuardrail | None = None,
    ) -> None:
        """装配执行器依赖。

        Args:
            segmenter: 图谱段提供者。
            retriever: 文献检索器。
            llm: 大模型端口，None 表示退化为事实 + 摘录拼接。
            doc_top_k: 文献召回条数。
            evidence_limit: 至少返回的文献证据条数。
        """
        self._segmenter = segmenter
        self._retriever = retriever
        self._llm = llm
        self._doc_top_k = doc_top_k
        self._evidence_limit = evidence_limit
        self._guardrail = guardrail or FactGuardrail(llm)

    def apply_overrides(self, *, doc_top_k: int | None = None) -> None:
        """在线更新文献段条数（管理端配置热改）。

        Args:
            doc_top_k: 新的文献召回条数；None 表示不改。
        """
        if doc_top_k is not None:
            self._doc_top_k = max(1, int(doc_top_k))

    # --- 对外 ---
    def run(self, ctx: ExecContext) -> Answer:
        """执行一次双路问答。

        Args:
            ctx: 执行上下文。

        Returns:
            双段证据的 Answer；必要时退化为单路。
        """
        notes: list[str] = []
        timings: dict[str, int] = {}

        segment = self._segmenter.collect(ctx)
        timings.update(segment.timings)
        notes.extend(segment.notes)

        facts = segment.text if segment.status is AnswerStatus.OK else ""
        if segment.failed:
            notes.append("知识图谱不可用，已仅使用文献回答")
        elif facts:
            pass
        else:
            notes.append("未从图谱命中相关实体，已仅使用文献回答")

        terms = entity_terms(facts, [item.title for item in segment.evidence])
        query = build_followup_query(ctx.text, terms)

        started = time.perf_counter()
        try:
            retrieval = retrieve_detailed(self._retriever, query, top_k=self._doc_top_k)
        except DomainError as exc:
            logger.warning("hybrid retrieval failed: %s", exc.code)
            retrieval = RetrievalResult(hits=(), failed=("dense", "sparse"))
        hits = list(retrieval.hits)
        timings["retrieve"] = _ms(started)
        notes.extend(degradation_notes(retrieval.failed))

        # 双路都空了：图谱挂了且检索也挂了才是「服务不可用」，否则是「没找到」
        if not facts and not hits:
            both_down = retrieval.unavailable and segment.failed
            return self._answer(
                ctx,
                BOTH_DOWN_TEXT if both_down else INSUFFICIENT_TEXT,
                AnswerStatus.ERROR if both_down else AnswerStatus.INSUFFICIENT,
                route=Route.RAG,
                timings=timings,
                notes=notes,
                degraded=True,
                intent=segment.intent,
            )

        if facts and not hits:
            notes.append("未检索到相关文献，仅使用图谱事实")
            route = Route.HYBRID
        elif hits and not facts:
            route = Route.RAG
        else:
            route = Route.HYBRID

        evidence = list(segment.evidence if facts else ())
        used_llm = False
        disputed: tuple[str, ...] = ()
        partially_filtered = False

        if not hits:
            text = facts
            status = AnswerStatus.OK
        else:
            started = time.perf_counter()
            text, used_llm, verdict = self._compose(ctx.text, facts, hits, notes, ctx.history)
            compose_ms = _ms(started)
            if compose_ms > 0:
                timings["compose"] = compose_ms
            status = AnswerStatus.OK if used_llm else AnswerStatus.DEGRADED
            if not used_llm:
                notes.append("回答生成组件不可用，以上为资料原文摘录")

            if verdict is not None and verdict.blocked:
                # 先按句删：文献段通常只有一两句没依据，整段丢掉会把可核实的
                # 结论一起扔掉，也会连带丢掉文献证据。删不干净才整段放弃。
                filtered = filter_unsupported(text, verdict.unsupported)
                if filtered.usable:
                    text = filtered.text
                    notes.append(note_for(filtered.removed))
                    disputed = verdict.unsupported
                    partially_filtered = True
                elif facts:
                    # 删不干净时退回原策略：文献部分不展示，也不再列文献证据。
                    # 图谱事实是结构化数据、有出处，仍然给。
                    # bare-false（没列原句）时不能说「有 0 处」，改成不带数字的说法
                    notes.append(
                        f"文献部分有 {len(verdict.unsupported)} 处内容无法在资料中核实，未予展示。"
                        if verdict.unsupported
                        else "文献部分未通过依据核对，未予展示。"
                    )
                    text = facts
                    status = AnswerStatus.DEGRADED
                else:
                    text = verdict.block_text or ""
                    status = AnswerStatus.INSUFFICIENT
                if not partially_filtered:
                    return self._answer(
                        ctx,
                        text,
                        status,
                        route=Route.RAG,
                        timings=timings,
                        notes=notes,
                        evidence=tuple(evidence),
                        degraded=True,
                        intent=segment.intent,
                        blocked=True,
                        disputed=verdict.unsupported,
                        cypher=segment.cypher,
                    )

            cited = cited_indices(text, len(hits))
            count = min(max(self._evidence_limit, max(cited, default=0)), len(hits))
            evidence.extend(self._doc_evidence(hits, count))

        return self._answer(
            ctx,
            text,
            status,
            route=route,
            timings=timings,
            notes=notes,
            evidence=tuple(evidence),
            degraded=(
                segment.failed
                or retrieval.degraded
                or not used_llm
                or not facts
                or partially_filtered
            ),
            intent=segment.intent,
            disputed=disputed,
            cypher=segment.cypher,
        )

    # --- 内部 ---
    def _compose(
        self,
        question: str,
        facts: str,
        hits: Sequence[DocumentHit],
        notes: list[str],
        history: Sequence[tuple[str, str]] = (),
    ) -> tuple[str, bool, GuardrailVerdict | None]:
        """把事实与文献综合成正文。

        Args:
            question: 用户原始问题。
            facts: 图谱事实文本。
            hits: 文献召回结果。
            notes: 用于追加清洗与依据说明的列表。
            history: 之前的对话轮次，只进提示词。

        Returns:
            (正文, 是否成功调用模型, 护栏结论)；拼摘录降级时结论为 None。
        """
        lines = [
            f"[{index}] {hit.chunk.text.strip()[:240]}"
            for index, hit in enumerate(hits, start=1)
        ]
        if self._llm is None or not getattr(self._llm, "available", False):
            return self._extractive(facts, lines), False, None

        prompt = build_fusion_prompt(
            question, facts, lines, history=transcript(history) if history else ""
        )
        try:
            raw = self._llm.complete(FUSION_SYSTEM, prompt, temperature=0.2)
        except Exception as exc:
            logger.warning("hybrid compose failed: %s", type(exc).__name__)
            return self._extractive(facts, lines), False, None

        text = raw.strip().strip("`").strip()
        # 依据检查失败不得阻断问答（需求 12.5），但也不能声称已核实
        try:
            check = sanitize_citations(text, len(hits))
            if check.invalid:
                notes.append(f"已移除 {len(check.invalid)} 处无效的文献引用标注")
            report = self._guardrail.check(text, "\n\n".join([facts, *[hit.chunk.text for hit in hits]]))
            if report.failed_to_check and report.failure_note:
                notes.append(report.failure_note)
            return check.text, True, report
        except Exception:
            logger.warning("hybrid grounding check failed", exc_info=True)
            notes.append("本次未能完成回答依据核对，请谨慎参考。")
            return text, True, None

    @staticmethod
    def _extractive(facts: str, lines: Sequence[str]) -> str:
        """模型不可用时的降级拼接。

        Args:
            facts: 图谱事实文本。
            lines: 已带编号的文献摘录行。

        Returns:
            事实 + 文献摘录的正文。
        """
        parts: list[str] = []
        if facts:
            parts.append(facts)
        if lines:
            parts.append("相关文献资料：\n" + "\n".join(lines[:2]))
        return "\n\n".join(parts).strip() or INSUFFICIENT_TEXT

    def _doc_evidence(self, hits: Sequence[DocumentHit], limit: int) -> list[Evidence]:
        """把文献命中转成证据，编号从 1 开始。

        Args:
            hits: 召回结果。
            limit: 最多返回条数。

        Returns:
            文献证据列表。
        """
        return [
            Evidence(
                kind=EvidenceKind.DOCUMENT,
                title=hit.chunk.title or hit.chunk.source,
                detail=f"[{index}] 第{hit.chunk.page}页",
                source=hit.chunk.source,
            )
            for index, hit in enumerate(hits[:limit], start=1)
        ]

    def _answer(
        self,
        ctx: ExecContext,
        text: str,
        status: AnswerStatus,
        *,
        route: Route,
        timings: dict[str, int],
        notes: list[str],
        evidence: tuple[Evidence, ...] = (),
        degraded: bool = False,
        intent: str | None = None,
        blocked: bool = False,
        disputed: tuple[str, ...] = (),
        cypher: str | None = None,
    ) -> Answer:
        """构造双路模式的 Answer。

        Args:
            ctx: 执行上下文。
            text: 正文。
            status: 状态。
            route: 实际路由（hybrid 或退化为 rag）。
            timings: 耗时。
            notes: 说明。
            evidence: 证据。
            degraded: 是否降级。
            intent: 图谱段判定的主意图，透传后回填 `meta.intent`。
            blocked: 是否被事实护栏拦截。
            disputed: 被判定为无依据的陈述。

        Returns:
            填好公共字段的 Answer。
        """
        return Answer(
            text=text,
            status=status,
            intent=intent,
            route=route,
            evidence=evidence,
            disclaimer=DISCLAIMER,
            degraded=degraded,
            mode=ctx.mode.value,
            timings=dict(timings),
            notes=tuple(dict.fromkeys(note for note in notes if note)),
            blocked=blocked,
            disputed=disputed,
            cypher=cypher,
        )


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: perf_counter 起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)
