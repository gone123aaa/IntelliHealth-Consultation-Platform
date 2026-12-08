"""多跳 Agent：用 LangGraph 编排「图谱事实 → 文献资料 → 综合回答」。

职责：
- 对多跳/需要文献补充的问题，先按主意图与并列意图查图谱，必要时补「药品→厂商」一跳。
- 再检索文献，最后用 LLM 综合（不可用时退化为事实清单）。
- 统一做引用清洗与依据检查。

主要定义：
- 常量：AGENT_SYSTEM / MAX_GRAPH_STEPS / MAX_DOCS。
- 状态：AgentState（LangGraph TypedDict）。
- 类：MultiHopAgent。

设计：节点是确定性的（可测试、不烧 token），只有最后的综合步骤用 LLM；
LLM 不可用时退化为事实清单，保证 NFR-AVA 可用性。
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from contexts.medical_qa.domain.errors import DomainError, GraphUnavailableError
from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.graph.formatter import format_answer
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.guardrail.filter import filter_unsupported, note_for
from contexts.medical_qa.domain.intent.classifier import Classification
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    DocumentHit,
    Entity,
    Evidence,
    EvidenceKind,
    Question,
    Route,
)
from contexts.medical_qa.domain.ports import GraphPort, LLMPort
from contexts.medical_qa.domain.rag.citation import cited_indices, sanitize_citations
from contexts.medical_qa.domain.strategy.plan import plan_hops, producer_hops

logger = logging.getLogger(__name__)

# 综合提示词：图谱事实优先，文献补充细节，必须带引用且不得编造
AGENT_SYSTEM = """你是大健康知识助手。请把【图谱事实】和【文献摘录】综合成一段中文回答。

要求：
1. 先用图谱事实回答“是什么/有哪些”，再用文献补充细节；
2. 引用文献时用 [n] 标注编号；
3. 不编造，资料没有的内容不写；
4. 3-6 句，不超过 300 字；大健康口径，不做诊断/处方结论；
5. 只输出回答正文，不要使用 Markdown。
"""

MAX_GRAPH_STEPS = 4
MAX_DOCS = 4


class AgentState(TypedDict, total=False):
    """LangGraph 在节点之间传递的状态。

    Attributes:
        question: 用户原始问题。
        intent: 主意图枚举值。
        alternates: 并列候选意图值。
        needs_producer: 是否需要补「药品→厂商」一跳。
        entities: 实体链接结果。
        facts: 已收集的图谱事实。
        documents: 文献召回结果。
        answer_text: 综合后的回答正文。
        compose_degraded: 综合阶段是否降级（模型未参与，正文是原始片段拼接）。
        compose_blocked: 综合结果是否被事实护栏拦下（文献部分不予展示）。
        compose_partial: 综合结果按句过滤过（隐藏了部分无依据内容，正文其余部分可用）。
    """

    question: str
    intent: str
    alternates: list[str]
    needs_producer: bool
    entities: list[Entity]
    facts: list[dict[str, Any]]
    documents: list[DocumentHit]
    answer_text: str
    compose_degraded: bool
    compose_blocked: bool
    compose_partial: bool


class MultiHopAgent:
    """基于 LangGraph 的多跳问答 Agent。

    Attributes:
        _graph: 图谱端口。
        _retriever: 检索器（可为 None，此时不检索文献）。
        _llm: 大模型端口（可为 None）。
        _graph_limit: 单次图谱查询行数上限。
        _doc_top_k: 文献召回条数。
        _app: 编译后的 LangGraph 应用。
    """

    def __init__(
        self,
        graph: GraphPort,
        retriever: Any | None,
        llm: LLMPort | None,
        *,
        graph_limit: int = 20,
        doc_top_k: int = 4,
    ) -> None:
        """初始化 Agent 并编译状态图。

        Args:
            graph: 图谱端口。
            retriever: 检索器，需实现 search(query, top_k=...)。
            llm: 大模型端口，None 时退化为事实清单。
            graph_limit: 单次图谱查询行数上限。
            doc_top_k: 文献召回条数。
        """
        self._graph = graph
        self._retriever = retriever
        self._llm = llm
        self._graph_limit = graph_limit
        self._doc_top_k = doc_top_k
        self._guardrail = FactGuardrail(llm)
        self._app = self._build_graph()

    # --- LangGraph 编排 ---
    def _build_graph(self):
        """构建并编译三节点状态图。

        Returns:
            可 invoke 的 LangGraph 应用：graph_facts → retrieve → compose。
        """
        builder = StateGraph(AgentState)
        builder.add_node("graph_facts", self._graph_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("compose", self._compose_node)
        builder.add_edge(START, "graph_facts")
        # 没有检索器时跳过 retrieve，直接进入综合
        builder.add_conditional_edges(
            "graph_facts",
            lambda state: "retrieve" if self._retriever is not None else "compose",
            {"retrieve": "retrieve", "compose": "compose"},
        )
        builder.add_edge("retrieve", "compose")
        builder.add_edge("compose", END)
        return builder.compile()

    def _graph_node(self, state: AgentState) -> AgentState:
        """节点：按主意图与并列意图收集图谱事实，必要时补厂商一跳。

        跳序由 `domain/strategy/plan.py` 的规则给出，与 graph 模式共用一个计划器——
        两种模式的差别只在「谁决定顺序」，不在「顺序规则本身」。

        Args:
            state: 当前状态。

        Returns:
            更新后的状态（facts 列表）。
        """
        facts = list(state.get("facts") or [])
        seen = {(str(fact.get("intent")), str(fact.get("entity"))) for fact in facts}
        entities = list(state.get("entities") or [])

        raw_primary = state.get("intent") or Intent.OPEN_QUESTION.value
        try:
            primary = Intent(raw_primary)
        except ValueError:
            primary = Intent.OPEN_QUESTION

        alternates: list[Intent] = []
        for raw in state.get("alternates") or []:
            try:
                intent = Intent(raw)
            except ValueError:
                continue
            if intent not in alternates:
                alternates.append(intent)

        drug_names: list[str] = []
        for hop in plan_hops(primary, alternates, entities, max_hops=MAX_GRAPH_STEPS):
            if len(facts) >= MAX_GRAPH_STEPS:
                break
            fact = self._run_query(hop.intent, hop.entity)
            if fact is None:
                continue
            key = (str(fact.get("intent")), str(fact.get("entity")))
            if key in seen:
                continue
            seen.add(key)
            facts.append(fact)
            if hop.intent in (Intent.DISEASE_DRUG, Intent.DRUG_DISEASE):
                drug_names.extend(fact.get("names") or [])

        # 多跳扩展：药品 → 厂商（仅在问题真的问到厂家时）
        if state.get("needs_producer"):
            for hop in producer_hops(drug_names):
                if len(facts) >= MAX_GRAPH_STEPS:
                    break
                follow = self._run_query(hop.intent, hop.entity)
                if not follow:
                    continue
                key = (str(follow.get("intent")), str(follow.get("entity")))
                if key in seen:
                    continue
                seen.add(key)
                facts.append(follow)
        return {"facts": facts}

    def _retrieve_node(self, state: AgentState) -> AgentState:
        """节点：召回文献资料；检索失败只降级为空列表。

        Args:
            state: 当前状态。

        Returns:
            更新后的状态（documents 列表）。
        """
        if self._retriever is None:
            return {"documents": []}
        try:
            hits = self._retriever.search(state["question"], top_k=self._doc_top_k)
        except DomainError as exc:
            logger.warning("agent retrieval failed: %s", exc.code)
            hits = []
        return {"documents": list(hits)}

    def _compose_node(self, state: AgentState) -> AgentState:
        """节点：把事实与文献综合成回答正文。

        Args:
            state: 当前状态。

        Returns:
            更新后的状态（answer_text / compose_degraded / compose_blocked / compose_partial）。
        """
        facts = state.get("facts") or []
        documents = state.get("documents") or []
        text, degraded, blocked, partial = self._compose(
            state["question"], facts, documents
        )
        return {
            "answer_text": text,
            "compose_degraded": degraded,
            "compose_blocked": blocked,
            "compose_partial": partial,
        }

    # --- 对外 ---
    def answer(self, question: Question, classification: Classification) -> Answer:
        """执行多跳问答。

        Args:
            question: 已完成实体链接的问题。
            classification: 意图分类结果（含并列意图与 needs_producer 信号）。

        Returns:
            带图谱/文献证据的 Answer；图谱不可用时向上抛出由上层降级。

        Raises:
            GraphUnavailableError: 图谱连接或查询失败（交由 QAService 回退 RAG）。
        """
        started = time.perf_counter()
        try:
            final: AgentState = self._app.invoke(
                {
                    "question": question.original,
                    "intent": classification.intent.value,
                    "alternates": [intent.value for intent in classification.alternates],
                    "needs_producer": bool(classification.signals.get("needs_producer")),
                    "entities": list(question.entities),
                    "facts": [],
                    "documents": [],
                }
            )
        except GraphUnavailableError:
            # 图谱故障必须上抛，交给 QAService 统一降级
            raise
        except Exception:
            logger.exception("agent failed")
            return replace(
                Answer(
                    text="服务暂时不可用，请稍后再试。",
                    status=AnswerStatus.ERROR,
                    route=Route.FALLBACK,
                ),
                disclaimer=DISCLAIMER,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        facts = final.get("facts") or []
        documents = final.get("documents") or []
        text = (final.get("answer_text") or "").strip()
        compose_degraded = bool(final.get("compose_degraded"))
        compose_blocked = bool(final.get("compose_blocked"))
        compose_partial = bool(final.get("compose_partial"))
        # 模型没参与的「答案」只是片段拼接：状态必须是 degraded，不能报 ok
        status = AnswerStatus.OK if text else AnswerStatus.INSUFFICIENT
        if text and compose_degraded:
            status = AnswerStatus.DEGRADED
        # 被拦截且没有图谱事实可回退时，正文只是一句说明，不能说「有答案」
        if compose_blocked and not facts:
            status = AnswerStatus.INSUFFICIENT
        # 两段都空：正文是「没找到」的固定文案，不能因为非空就报 ok
        if not facts and not documents:
            status = AnswerStatus.INSUFFICIENT

        # 依据正文实际引用到的编号决定证据条数
        cited = cited_indices(text, len(documents))
        evidence_count = min(max(3, max(cited, default=0)), len(documents))

        evidence: list[Evidence] = []
        for fact in facts:
            evidence.append(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=fact["title"],
                    detail=fact.get("label") or "知识图谱",
                )
            )
        for index, hit in enumerate(documents[:evidence_count], start=1):
            evidence.append(
                Evidence(
                    kind=EvidenceKind.DOCUMENT,
                    title=hit.chunk.title or hit.chunk.source,
                    detail=f"[{index}] 第{hit.chunk.page}页",
                    source=hit.chunk.source,
                )
            )

        return replace(
            Answer(
                text=text,
                status=status,
                intent=classification.intent.value,
                route=Route.AGENT,
                evidence=tuple(evidence),
                degraded=compose_degraded
                or compose_partial
                or not (self._llm and getattr(self._llm, "available", False)),
                blocked=compose_blocked,
            ),
            disclaimer=DISCLAIMER,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    # --- 内部工具 ---
    def _run_query(self, intent: Intent, entity: Entity) -> dict[str, Any] | None:
        """执行单跳查询并整理成事实字典。

        Args:
            intent: 本跳意图。
            entity: 本跳主体实体。

        Returns:
            事实字典（intent/entity/label/title/names/text）；无结果返回 None。

        Raises:
            GraphUnavailableError: 图谱连接或查询失败。
        """
        try:
            result = self._graph.execute(build_query(intent, entity, limit=self._graph_limit))
        except GraphUnavailableError:
            raise
        except DomainError as exc:
            logger.warning("agent graph step failed: %s", exc.code)
            return None
        if result.empty:
            return None

        spec = SPECS[intent]
        if spec.kind == "property" and spec.properties:
            value = result.rows[0].get(spec.properties[0])
            if not value:
                return None
            names = [str(value)]
            text = format_answer(intent, entity, result).text
        else:
            names = [str(row.get("name")) for row in result.rows if row.get("name")]
            if not names:
                return None
            text = format_answer(intent, entity, result).text
        return {
            "intent": intent.value,
            "entity": entity.name,
            "label": spec.label_cn,
            "title": entity.name,
            "names": names,
            "text": text,
        }

    def _compose(
        self, question: str, facts: list[dict], documents: list[DocumentHit]
    ) -> tuple[str, bool, bool, bool]:
        """把事实与文献拼成提示词并调用 LLM 综合。

        Args:
            question: 用户原始问题。
            facts: 图谱事实列表。
            documents: 文献召回结果。

        Returns:
            `(正文, 是否降级, 是否被护栏拦截, 是否按句过滤)`；模型不可用或调用失败时
            正文是原始片段拼接，降级为 True。被拦截时只上图谱事实（有的话），文献部分
            不予展示；按句过滤成功时正文保留可核实部分，仅标记 compose_partial。
        """
        fact_lines = "\n".join(f"- {fact['text']}" for fact in facts)
        doc_lines = "\n".join(
            f"[{i}] {hit.chunk.text.strip()[:240]}"
            for i, hit in enumerate(documents, start=1)
        )
        if not fact_lines and not doc_lines:
            return (
                "现有资料中没有找到与该问题直接相关的内容。"
                "本平台的资料是中文医学期刊文献（临床研究、指南解读与基础实验研究），"
                "不含药品说明书、中药方剂与药典资料。",
                False,
                False,
                False,
            )

        degraded = False
        llm_ready = self._llm is not None and getattr(self._llm, "available", False)
        if llm_ready:
            user = (
                f"【图谱事实】\n{fact_lines or '（无）'}\n\n"
                f"【文献摘录】\n{doc_lines or '（无）'}\n\n【问题】{question}"
            )
            try:
                text = self._llm.complete(AGENT_SYSTEM, user, temperature=0.2).strip()
            except Exception as exc:
                logger.warning("agent compose failed: %s", type(exc).__name__)
                text = self._fallback_text(fact_lines, doc_lines)
                degraded = True
        else:
            text = self._fallback_text(fact_lines, doc_lines)
            degraded = True

        if degraded:
            # 正文是原文片段拼接，没有「模型编造」的可能，不再花一次调用去核它
            return text, True, False, False

        # 统一清洗越界引用并核查依据
        check = sanitize_citations(text, len(documents))
        text = check.text
        notes: list[str] = []
        if check.invalid:
            notes.append(f"已移除 {len(check.invalid)} 处无效的文献引用标注")
        try:
            report = self._guardrail.check(
                text,
                "\n\n".join([fact["text"] for fact in facts] + [hit.chunk.text for hit in documents]),
            )
        except Exception:
            # 护栏自身出问题也不能把这次问答带走：放行，但必须留痕
            logger.warning("agent grounding check failed", exc_info=True)
            notes.append("本次未能完成回答依据核对，请谨慎参考。")
            if notes:
                text = f"{text}\n\n（{'；'.join(notes)}）"
            return text, degraded, False, False
        if report.blocked:
            # 先按句删：只隐藏没依据的句子，保留同一段里能核实的内容。
            # 删除不干净（有断言对不上句子）时退回整段放弃，避免漏出未核实内容。
            filtered = filter_unsupported(text, report.unsupported)
            if filtered.usable:
                notes.append(note_for(filtered.removed))
                return f"{filtered.text}\n\n（{'；'.join(notes)}）", False, False, True
            # 有编造：模型答案不展示。图谱事实是结构化数据、有出处，仍然给。
            if fact_lines:
                # bare-false（没列原句）时不能说「有 0 处」，改成不带数字的说法
                reason = (
                    f"文献部分有 {len(report.unsupported)} 处内容无法在资料中核实，未予展示。"
                    if report.unsupported
                    else "文献部分未通过依据核对，未予展示。"
                )
                return (
                    f"{fact_lines}\n\n（{reason}）",
                    True,
                    True,
                    False,
                )
            return report.block_text or "", True, True, False
        if report.failed_to_check and report.failure_note:
            notes.append(report.failure_note)
        if notes:
            text = f"{text}\n\n（{'；'.join(notes)}）"
        return text, degraded, False, False

    @staticmethod
    def _fallback_text(fact_lines: str, doc_lines: str) -> str:
        """LLM 不可用时的降级拼接。

        只摘前三条、每条截断到 120 字：这一段是「模型没参与」时的兜底，
        把整段 OCR 原文倒出来既读不下去，也会被误当成正式回答。

        Args:
            fact_lines: 已拼接的图谱事实文本。
            doc_lines: 已拼接的文献摘录文本。

        Returns:
            事实与文献片段拼接的正文。
        """
        parts: list[str] = []
        if fact_lines:
            parts.append(fact_lines)
        if doc_lines:
            snippets = [line[:120] for line in doc_lines.splitlines() if line.strip()][:3]
            parts.append("相关文献资料（生成模型不可用，以下为检索片段）：\n" + "\n".join(snippets))
        return "\n\n".join(parts)
