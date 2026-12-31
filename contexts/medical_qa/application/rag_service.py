"""开放式问答用例：检索 → 生成 → 依据检查 → 引用。

职责：
- 对开放式问题执行混合检索，并在有 LLM 时生成带引用的回答。
- LLM 不可用时退化为资料摘录；无召回时返回依据不足。
- 清洗无效引用、检查回答依据，并把提示追加到正文。

主要定义：
- 常量：MAX_ANSWER_CHARS。
- 协议：RetrieverLike。
- 类：RagAnswerService。
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Callable, Protocol, Sequence

from contexts.medical_qa.application.context import transcript
from contexts.medical_qa.domain.errors import DomainError
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail, GuardrailVerdict
from contexts.medical_qa.domain.guardrail.filter import filter_unsupported, note_for
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    DocumentChunk,
    DocumentHit,
    Evidence,
    EvidenceKind,
    Route,
)
from contexts.medical_qa.domain.ports import LLMPort
from contexts.medical_qa.domain.rag.citation import cited_indices, sanitize_citations
from contexts.medical_qa.domain.rag.prompt import INSUFFICIENT_ANSWER, RAG_SYSTEM, build_user_prompt
from contexts.medical_qa.domain.rag.retriever import RetrievalResult, degradation_notes, retrieve_detailed

logger = logging.getLogger(__name__)

MAX_ANSWER_CHARS = 900


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: `time.perf_counter()` 的起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)

# 两路检索都失败时的文案：说「服务不可用」，不说「没有资料」（需求 12.2）
RETRIEVAL_DOWN_ANSWER = "资料检索暂时不可用，无法为您查找依据，请稍后再试。"


class RetrieverLike(Protocol):
    """检索器的结构化协议，便于测试注入假实现。"""

    def search(self, query: str, *, top_k: int | None = None) -> list[DocumentHit]:
        """执行检索。

        Args:
            query: 检索文本。
            top_k: 覆盖默认返回条数。

        Returns:
            命中列表；无结果时返回空列表。
        """
        ...


class RagAnswerService:
    """开放式问答用例。

    Attributes:
        _retriever: 检索器。
        _llm: 大模型端口（可为 None）。
        _top_k: 检索条数。
        _evidence_limit: 默认返回的证据条数。
    """

    def __init__(
        self,
        retriever: RetrieverLike,
        llm: LLMPort | None,
        *,
        top_k: int = 6,
        evidence_limit: int = 3,
        guardrail: FactGuardrail | None = None,
        temperature: float = 0.2,
        neighbor_lookup: Callable[[str], Sequence[DocumentChunk]] | None = None,
    ) -> None:
        """初始化开放式问答用例。

        Args:
            retriever: 检索器。
            llm: 大模型端口，None 表示只做资料摘录。
            top_k: 检索条数。
            evidence_limit: 默认证据条数。
            guardrail: 事实护栏；不传则用当前模型新建一个。
            temperature: 生成温度。0 表示可复现——护栏判定用的就是 0，
                两边不同温会导致「同一句这次被拦、下次放行」。
            neighbor_lookup: 可选，chunk_id → 相邻文本块列表（small-to-big 扩展）；
                None 表示不扩展参考资料。
        """
        self._retriever = retriever
        self._llm = llm
        self._top_k = top_k
        self._evidence_limit = evidence_limit
        self._guardrail = guardrail or FactGuardrail(llm)
        self._temperature = temperature
        self._neighbor_lookup = neighbor_lookup

    def answer(self, question: str, history: Sequence[tuple[str, str]] = ()) -> Answer:
        """回答一个开放式问题。

        Args:
            question: 用户问题（有上文时是改写后的版本）。
            history: 之前的对话轮次；只用于提示词，不参与检索。

        Returns:
            带证据与提示的 Answer；无召回为 `insufficient`，检索整体不可用为 `error`。
        """
        started = time.perf_counter()
        transcript_text = transcript(history) if history else ""
        try:
            result = retrieve_detailed(self._retriever, question, top_k=self._top_k)
        except DomainError as exc:
            logger.warning("retrieval failed: %s", exc.code)
            result = RetrievalResult(hits=(), failed=("dense", "sparse"))

        # 检索阶段耗时：与生成阶段分开，供响应体 timings 使用
        retrieve_ms = int((time.perf_counter() - started) * 1000)
        hits = list(result.hits)
        retrieval_notes = degradation_notes(result.failed)

        # 两路检索都挂了：这是服务故障，不能对用户说「没有找到资料」（需求 12.2）
        if result.unavailable:
            return replace(
                Answer(
                    text=RETRIEVAL_DOWN_ANSWER,
                    status=AnswerStatus.ERROR,
                    route=Route.RAG,
                    notes=tuple(retrieval_notes),
                ),
                disclaimer=DISCLAIMER,
                degraded=True,
                elapsed_ms=retrieve_ms,
                timings={"retrieve": retrieve_ms},
            )

        # 没有任何召回：明确说明资料不足，不编造
        if not hits:
            return replace(
                Answer(
                    text=INSUFFICIENT_ANSWER,
                    status=AnswerStatus.INSUFFICIENT,
                    route=Route.RAG,
                    notes=tuple(retrieval_notes),
                ),
                disclaimer=DISCLAIMER,
                degraded=bool(retrieval_notes),
                elapsed_ms=retrieve_ms,
                timings={"retrieve": retrieve_ms},
            )

        used_llm = False
        generate_ms = 0
        if self._llm is not None and getattr(self._llm, "available", False):
            try:
                started_llm = time.perf_counter()
                text = self._llm.complete(
                    RAG_SYSTEM,
                    build_user_prompt(
                        question,
                        hits,
                        history=transcript_text,
                        neighbors=self._neighbors_for(hits),
                    ),
                    temperature=self._temperature,
                )
                generate_ms = _ms(started_llm)
                text = self._clean(text)
                used_llm = True
            except Exception as exc:
                # 生成失败退化为摘录，不把异常暴露给用户
                logger.warning("rag generation failed: %s", type(exc).__name__)
                text = self._extractive(hits)
        else:
            text = self._extractive(hits)

        status = AnswerStatus.OK if used_llm else AnswerStatus.DEGRADED
        notes: list[str] = list(retrieval_notes)
        if not used_llm:
            notes.append("回答生成组件不可用，以上为资料原文摘录。")

        # 「生成」与「核查」是两次独立的模型调用，分开计时才能看出慢在哪一段。
        # 正文是资料原文摘录时不再送核（没有「模型编造」的可能，白花 3~13 秒）。
        text, verdict, guard_ms = self._apply_checks(text, hits, notes, check_grounding=used_llm)
        timings = {
            "retrieve": retrieve_ms,
            "generate": generate_ms,
            "guard": guard_ms,
            "compose": max(0, _ms(started) - retrieve_ms),
        }

        disputed: tuple[str, ...] = ()
        if verdict is not None and verdict.blocked:
            # 先按句删：护栏通常只指出一两处具体事实，整段丢掉会把能核实的
            # 结论和文献证据一起扔掉。删不干净（有断言对不上句子）才整段拦。
            filtered = filter_unsupported(text, verdict.unsupported)
            if filtered.usable:
                text = filtered.text
                notes.append(note_for(filtered.removed))
                disputed = verdict.unsupported
            else:
                # 有编造：模型答案不展示，也不贴资料摘录、不列文献证据——
                # 底下挂着 6 条依据、上面写着「已不予展示」，是自相矛盾的。
                return replace(
                    Answer(
                        text=verdict.block_text or "",
                        status=AnswerStatus.INSUFFICIENT,
                        route=Route.RAG,
                        evidence=(),
                        blocked=True,
                        disputed=verdict.unsupported,
                    ),
                    disclaimer=DISCLAIMER,
                    degraded=True,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    timings=timings,
                )

        text = text.strip()
        if notes:
            text = f"{text}\n\n（{' '.join(notes)}）"

        # 引用到第几条，evidence 就至少给到第几条
        cited = cited_indices(text, len(hits))
        evidence_count = min(max(self._evidence_limit, max(cited, default=0)), len(hits))

        return replace(
            Answer(
                text=text[: MAX_ANSWER_CHARS + 120],
                status=status,
                route=Route.RAG,
                evidence=self._evidence(hits, evidence_count),
                disputed=disputed,
            ),
            disclaimer=DISCLAIMER,
            degraded=not used_llm or bool(retrieval_notes) or bool(disputed),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            timings=timings,
        )

    # --- 内部 ---
    def _neighbors_for(self, hits: Sequence[DocumentHit]) -> dict[str, list[DocumentChunk]]:
        """为每个命中块收集相邻块（small-to-big），供提示词拼装使用。

        跳过已经是命中的块（它们有自己的 [n] 编号），同一邻块不重复附加；
        邻块查询失败时静默忽略，不影响正常回答。

        Args:
            hits: 本次命中的文献块。

        Returns:
            中心块 ID → 需要附加的相邻块列表。
        """
        if self._neighbor_lookup is None:
            return {}
        hit_ids = {hit.chunk.chunk_id for hit in hits}
        seen: set[str] = set()
        result: dict[str, list[DocumentChunk]] = {}
        for hit in hits:
            try:
                candidates = self._neighbor_lookup(hit.chunk.chunk_id)
            except Exception:
                logger.warning("neighbor lookup failed for %s", hit.chunk.chunk_id, exc_info=True)
                candidates = ()
            picked: list[DocumentChunk] = []
            for chunk in candidates or ():
                if chunk.chunk_id in hit_ids or chunk.chunk_id in seen:
                    continue
                seen.add(chunk.chunk_id)
                picked.append(chunk)
            if picked:
                result[hit.chunk.chunk_id] = picked
        return result

    def _apply_checks(
        self,
        text: str,
        hits: Sequence[DocumentHit],
        notes: list[str],
        *,
        check_grounding: bool = True,
    ) -> tuple[str, GuardrailVerdict | None, int]:
        """清洗引用并按需核对依据（需求 12.5）。

        核查失败**不阻断问答**：放行，但把「本次未完成核对」写进 notes，
        不能让用户以为这份答案核过了。

        Args:
            text: 待检查的正文。
            hits: 召回结果。
            notes: 需要追加说明的列表。
            check_grounding: 是否送事实护栏；正文是原文摘录时传 False。

        Returns:
            (清洗后的正文, 护栏结论或 None, 本步耗时毫秒)。
        """
        started = time.perf_counter()
        try:
            check = sanitize_citations(text, len(hits))
        except Exception:
            logger.warning("citation sanitize failed", exc_info=True)
            notes.append("本次未能完成引用清洗，请谨慎参考。")
            return text, None, _ms(started)
        text = check.text
        if check.invalid:
            notes.append(f"已移除 {len(check.invalid)} 处无效的文献引用标注。")
        if not check_grounding:
            return text, None, _ms(started)
        try:
            neighbors = self._neighbors_for(hits)
            context_parts: list[str] = []
            for hit in hits:
                context_parts.append(hit.chunk.text)
                for neighbor in neighbors.get(hit.chunk.chunk_id, ()):
                    context_parts.append(neighbor.text)
            report = self._guardrail.check(text, "\n\n".join(context_parts))
        except Exception:
            # 护栏自身出问题也不能把这次问答带走：放行，但必须留痕
            logger.warning("grounding check failed", exc_info=True)
            notes.append("本次未能完成回答依据核对，请谨慎参考。")
            return text, None, _ms(started)
        if report.failed_to_check and report.failure_note:
            notes.append(report.failure_note)
        return text, report, _ms(started)

    @staticmethod
    def _clean(text: str) -> str:
        """清理模型输出中的代码块标记与多余前缀。

        Args:
            text: 模型原始输出。

        Returns:
            去掉外层反引号、「根据参考资料」前缀后的正文（截断到 900 字）。
        """
        cleaned = text.strip().strip("`").strip()
        cleaned = cleaned.replace("根据参考资料", "").strip()
        if cleaned.startswith("（") and cleaned.endswith("）"):
            cleaned = cleaned[1:-1]
        return cleaned[:MAX_ANSWER_CHARS]

    @staticmethod
    def _extractive(hits: Sequence[DocumentHit]) -> str:
        """从最佳命中中摘录一段原文作为降级回答。

        Args:
            hits: 召回结果（非空）。

        Returns:
            带 [1] 标记的摘录文本。
        """
        top = hits[0]
        snippet = top.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + "…"
        return f"现有资料中与该问题最相关的内容如下：[1] {snippet}"

    def _evidence(self, hits: Sequence[DocumentHit], limit: int) -> tuple[Evidence, ...]:
        """把召回结果转换为证据列表。

        Args:
            hits: 召回结果。
            limit: 最多返回的证据条数。

        Returns:
            文档证据元组，编号与正文引用一致。
        """
        items: list[Evidence] = []
        for index, hit in enumerate(hits[:limit], start=1):
            items.append(
                Evidence(
                    kind=EvidenceKind.DOCUMENT,
                    title=hit.chunk.title or hit.chunk.source,
                    detail=f"[{index}] 第{hit.chunk.page}页",
                    source=hit.chunk.source,
                )
            )
        return tuple(items)
