"""路由：决定一次提问走图谱、文献、混合（Agent）还是直接回答。

职责：
- 根据意图类型与多跳/文献信号，选择最省的执行路径（需求 FR-024/FR-025）。
- 不执行任何查询，只产出路由决策。

主要定义：
- 数据类：RouteDecision。
- 类：QuestionRouter。
"""

from __future__ import annotations

from dataclasses import dataclass

from contexts.medical_qa.domain.intent.classifier import Classification
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import Route


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """路由决策结果。

    Attributes:
        route: 选定的路由。
        reason: 决策原因，写入日志便于排查。
    """

    route: Route
    reason: str


class QuestionRouter:
    """基于意图与信号的轻量路由器。

    Attributes:
        _agent_available: 是否装配了多跳 Agent。
        _strategy: 路由表版本，`v0` 为引入四模式前的行为，`v1` 会把
            「需要文献」的问题交给 hybrid（双路）而不是 agent。
    """

    def __init__(
        self,
        *,
        agent_available: bool = True,
        strategy: str = "v0",
        hybrid_available: bool = True,
    ) -> None:
        """初始化路由器。

        Args:
            agent_available: 是否装配了多跳 Agent；未装配时复杂问题退化为 Hybrid。
            strategy: 路由表版本，v0 / v1。
            hybrid_available: 是否装配了双路执行器；未装配时 v1 不会把问题判给 hybrid。
        """
        self._agent_available = agent_available
        self._hybrid_available = hybrid_available
        self._strategy = "v1" if str(strategy).strip().lower() == "v1" else "v0"

    def decide(self, classification: Classification) -> RouteDecision:
        """给出本次提问的路由。

        Args:
            classification: 意图分类结果（含 multi_hop / needs_document 信号）。

        Returns:
            路由决策；简单问题为 graph，复杂问题为 agent，开放式为 rag。
        """
        intent = classification.intent
        # 非问答类直接返回，不查任何数据源
        if intent in (Intent.UNSAFE, Intent.SMALLTALK):
            return RouteDecision(Route.DIRECT, "non_qa")
        if intent in (Intent.OPEN_QUESTION, Intent.UNKNOWN):
            return RouteDecision(Route.RAG, "open_question")

        if not classification.is_graph_intent:
            return RouteDecision(Route.RAG, "no_graph_intent")

        needs_document = bool(classification.signals.get("needs_document"))

        # v1：需要文献的问题交给双路，让图谱事实参与检索扩展；多跳仍归 agent
        if self._strategy == "v1":
            if needs_document and self._hybrid_available:
                return RouteDecision(Route.HYBRID, "document_hint_v1")
            if classification.multi_hop and self._agent_available:
                return RouteDecision(Route.AGENT, "multi_hop_v1")
            return RouteDecision(Route.GRAPH, "fixed_qa_v1")

        # v0：多跳或需要文献时交给 Agent（一次完成图谱 + 检索 + 综合）
        complex_question = classification.multi_hop or needs_document
        if complex_question and self._agent_available:
            return RouteDecision(Route.AGENT, "multi_hop_or_document")
        # 没有 Agent 但需要文献：退化为 Hybrid 标记，由既有流程处理
        if needs_document:
            return RouteDecision(Route.HYBRID, "document_hint")
        return RouteDecision(Route.GRAPH, "fixed_qa")
