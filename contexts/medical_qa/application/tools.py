"""工具注册表：agent 模式可调用的四个工具。

职责：
- 定义工具的 JSON Schema（模型看到的部分）与真实实现（程序执行的部分）。
- 把工具内部异常统一转成**文本**返回给模型，而不是抛出——让模型有机会换工具，
  而不是整轮对话崩掉。
- 每次调用同时产出证据，供执行器汇总。

主要定义：
- 数据类：ToolOutcome。
- 常量：TOOL_SPECS。
- 类：ToolBox。

工具与图谱/文献能力一一对应：`graph_template`（模板）、`nl2cypher`（兜底）、
`doc_search`（文献）、`drug_producer`（多跳）。它们**共用** graph 模式同一套
只读校验与结构白名单，不另开通道。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from contexts.medical_qa.domain.errors import DomainError
from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.graph.formatter import format_answer
from contexts.medical_qa.domain.graph.verification import verify_schema
from contexts.medical_qa.domain.intent.taxonomy import GRAPH_INTENTS, Intent
from contexts.medical_qa.domain.model import (
    DocumentHit,
    Entity,
    EntityLabel,
    Evidence,
    EvidenceKind,
)
from contexts.medical_qa.domain.ports import GraphInspectorPort, GraphPort

logger = logging.getLogger(__name__)

_INTENT_VALUES = [intent.value for intent in GRAPH_INTENTS]


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """一次工具调用的结果。

    Attributes:
        text: 回填给模型的文本（成功是数据，失败是错误说明）。
        ok: 是否成功。
        note: 失败原因或补充说明。
        evidence: 本次调用产生的证据。
    """

    text: str
    ok: bool = True
    note: str | None = None
    evidence: tuple[Evidence, ...] = ()


class RetrieverLike(Protocol):
    """检索器最小接口。"""

    def search(self, query: str, *, top_k: int | None = None) -> list[DocumentHit]:
        """执行检索。"""
        ...


class PlannerLike(Protocol):
    """NL2Cypher 生成器最小接口。"""

    def generate(self, question: str, *, name: str | None = None, hint: str | None = None):
        """生成查询计划。"""
        ...


TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "graph_template",
            "description": (
                "用预定义关系查询知识图谱，适用于「有哪些」这类关系型问题：疾病-症状、疾病-药品、"
                "疾病-饮食宜忌、疾病-检查、疾病-科室、药品-疾病、症状-疾病、食品-疾病、检查-疾病、药品-厂商。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "intent": {
                        "type": "string",
                        "enum": _INTENT_VALUES,
                        "description": "关系意图。DISEASE_SYMPTOM 表示「疾病→症状」，反向意图以 _DISEASE 结尾。",
                    },
                    "entity": {
                        "type": "string",
                        "description": "实体标准名称，例如「高血压」。必须是图谱中已有的名称。",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回条数上限，默认 20。",
                    },
                },
                "required": ["intent", "entity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nl2cypher",
            "description": (
                "当问题超出预定义关系、但仍是图谱能表达的查询时使用。"
                "由系统生成只读 Cypher 并强制执行验证；失败会返回错误原因。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要查询的自然语言问题。"},
                    "entity": {
                        "type": "string",
                        "description": "可选：问题中的实体标准名，用于参数化。",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "doc_search",
            "description": (
                "检索医学文献，适用于治疗、预防、病因机制、副作用、日常注意事项、"
                "饮食运动建议这类需要文字解释的问题。返回带页码的文献片段。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索式，包含关键实体与意图词。"},
                    "top_k": {"type": "integer", "description": "召回条数，默认 4。"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drug_producer",
            "description": "查询某个药品的生产厂商。仅在用户明确问到厂家/生产商时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "description": "药品标准名，例如「硝苯地平」。"},
                },
                "required": ["drug"],
            },
        },
    },
)


class ToolBox:
    """四个工具的实现集合。

    Attributes:
        _graph: 图谱端口。
        _retriever: 文献检索器。
        _planner: NL2Cypher 生成器（可为 None，此时该工具返回不可用）。
        _inspector: 结构自省端口（可为 None，此时跳过结构校验）。
        _limit: 图谱查询行数上限。
        _doc_top_k: 文献默认召回条数。
    """

    def __init__(
        self,
        graph: GraphPort,
        retriever: RetrieverLike | None = None,
        *,
        planner: PlannerLike | None = None,
        inspector: GraphInspectorPort | None = None,
        limit: int = 20,
        doc_top_k: int = 4,
    ) -> None:
        """装配工具依赖。

        Args:
            graph: 图谱端口。
            retriever: 文献检索器。
            planner: NL2Cypher 生成器。
            inspector: 结构自省端口。
            limit: 图谱查询行数上限。
            doc_top_k: 文献默认召回条数。
        """
        self._graph = graph
        self._retriever = retriever
        self._planner = planner
        self._inspector = inspector
        self._limit = limit
        self._doc_top_k = doc_top_k

    def specs(self) -> tuple[dict[str, Any], ...]:
        """返回工具定义（可直接交给模型绑定）。

        Returns:
            工具 JSON Schema 元组。
        """
        return TOOL_SPECS

    def call(self, name: str, args: Mapping[str, Any] | None) -> ToolOutcome:
        """执行一次工具调用。

        Args:
            name: 工具名。
            args: 模型给出的参数，可能缺失或类型错误。

        Returns:
            `ToolOutcome`；任何失败都以文本形式返回，不抛异常。
        """
        payload = dict(args or {})
        try:
            if name == "graph_template":
                return self._graph_template(payload)
            if name == "nl2cypher":
                return self._nl2cypher(payload)
            if name == "doc_search":
                return self._doc_search(payload)
            if name == "drug_producer":
                return self._drug_producer(payload)
        except DomainError as exc:
            logger.info("tool %s failed: %s", name, exc.code)
            return ToolOutcome(text=f"错误：{exc.user_message}", ok=False, note=exc.code)
        except Exception as exc:  # 工具绝不能把异常抛给循环
            logger.warning("tool %s crashed: %s", name, type(exc).__name__)
            return ToolOutcome(text="错误：工具执行失败。", ok=False, note=type(exc).__name__)
        return ToolOutcome(text=f"错误：未知工具 {name}。", ok=False, note="unknown_tool")

    # --- 各工具 ---
    def _graph_template(self, args: Mapping[str, Any]) -> ToolOutcome:
        """按预定义关系查图谱。

        Args:
            args: 含 intent / entity / limit 的参数字典。

        Returns:
            查询结果文本与图谱证据。
        """
        raw_intent = str(args.get("intent") or "").strip()
        entity_name = str(args.get("entity") or "").strip()
        if raw_intent not in _INTENT_VALUES:
            return ToolOutcome(
                text=f"错误：不支持的 intent。可用值：{', '.join(_INTENT_VALUES[:6])} 等。",
                ok=False,
                note="bad_intent",
            )
        if not entity_name:
            return ToolOutcome(text="错误：缺少 entity 参数。", ok=False, note="missing_entity")

        intent = Intent(raw_intent)
        entity = Entity(name=entity_name, label=_subject_label(intent))
        limit = _as_int(args.get("limit"), self._limit)
        result = self._graph.execute(build_query(intent, entity, limit=limit))
        if result.empty:
            return ToolOutcome(
                text=f"图谱中没有「{entity_name}」的{raw_intent}数据。",
                ok=True,
                note="empty",
            )
        formatted = format_answer(intent, entity, result)
        return ToolOutcome(
            text=formatted.text,
            evidence=(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=entity_name,
                    detail=formatted.evidence[0].detail if formatted.evidence else "知识图谱",
                ),
            ),
        )

    def _nl2cypher(self, args: Mapping[str, Any]) -> ToolOutcome:
        """生成并执行只读 Cypher。

        Args:
            args: 含 question / entity 的参数字典。

        Returns:
            查询结果文本与图谱证据。
        """
        if self._planner is None:
            return ToolOutcome(text="错误：自动查询能力不可用。", ok=False, note="no_planner")
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolOutcome(text="错误：缺少 question 参数。", ok=False, note="missing_question")
        entity_name = str(args.get("entity") or "").strip() or None

        query = self._planner.generate(question, name=entity_name)
        schema = self._inspector.schema() if self._inspector is not None else None
        if schema is not None:
            verify_schema(query.cypher, schema)
        if self._inspector is not None:
            self._inspector.explain(query)

        result = self._graph.execute(query)
        names = [
            str(row.get("name") or row.get("title"))
            for row in result.rows
            if row.get("name") or row.get("title")
        ]
        if not names:
            return ToolOutcome(text="查询成功，但图谱中没有匹配数据。", ok=True, note="empty")
        return ToolOutcome(
            text="图谱查询结果：" + "、".join(names),
            evidence=(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=entity_name or "知识图谱",
                    detail="自动生成的图谱查询",
                ),
            ),
        )

    def _doc_search(self, args: Mapping[str, Any]) -> ToolOutcome:
        """检索文献。

        Args:
            args: 含 query / top_k 的参数字典。

        Returns:
            带编号的文献摘录与文献证据。
        """
        if self._retriever is None:
            return ToolOutcome(text="错误：文献检索不可用。", ok=False, note="no_retriever")
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolOutcome(text="错误：缺少 query 参数。", ok=False, note="missing_query")
        top_k = _as_int(args.get("top_k"), self._doc_top_k)
        hits = list(self._retriever.search(query, top_k=top_k))
        if not hits:
            return ToolOutcome(text="没有检索到相关文献。", ok=True, note="empty")

        lines = [
            f"[{index}] {hit.chunk.source} 第{hit.chunk.page}页：{hit.chunk.text.strip()[:180]}"
            for index, hit in enumerate(hits, start=1)
        ]
        evidence = tuple(
            Evidence(
                kind=EvidenceKind.DOCUMENT,
                title=hit.chunk.title or hit.chunk.source,
                detail=f"[{index}] 第{hit.chunk.page}页",
                source=hit.chunk.source,
            )
            for index, hit in enumerate(hits, start=1)
        )
        return ToolOutcome(text="\n".join(lines), evidence=evidence)

    def _drug_producer(self, args: Mapping[str, Any]) -> ToolOutcome:
        """查询药品厂商。

        Args:
            args: 含 drug 的参数字典。

        Returns:
            厂商列表文本与图谱证据。
        """
        drug = str(args.get("drug") or "").strip()
        if not drug:
            return ToolOutcome(text="错误：缺少 drug 参数。", ok=False, note="missing_drug")
        entity = Entity(name=drug, label=EntityLabel.DRUG)
        result = self._graph.execute(build_query(Intent.DRUG_PRODUCER, entity, limit=self._limit))
        if result.empty:
            return ToolOutcome(text=f"图谱中没有「{drug}」的厂商信息。", ok=True, note="empty")
        names = [str(row.get("name")) for row in result.rows if row.get("name")]
        return ToolOutcome(
            text=f"「{drug}」的厂商：{'、'.join(names)}",
            evidence=(
                Evidence(kind=EvidenceKind.GRAPH, title=drug, detail="药品-厂商"),
            ),
        )


def _subject_label(intent: Intent) -> EntityLabel:
    """推断意图的主体标签，仅用于构造查询实体。

    Args:
        intent: 图谱意图。

    Returns:
        主体实体标签；未知意图退回 Disease。
    """
    from contexts.medical_qa.domain.intent.taxonomy import SPECS

    spec = SPECS.get(intent)
    return spec.subject if spec is not None and spec.subject is not None else EntityLabel.DISEASE


def _as_int(value: Any, default: int) -> int:
    """把模型给出的参数安全转为整数。

    Args:
        value: 原始值（可能是字符串、None 或非法内容）。
        default: 转换失败时的回退值。

    Returns:
        夹在 1~50 之间的整数。
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, 50))


def dumps_args(args: Mapping[str, Any]) -> str:
    """把参数序列化为工具调用协议需要的字符串。

    Args:
        args: 参数字典。

    Returns:
        JSON 字符串（保留中文）。
    """
    return json.dumps(dict(args), ensure_ascii=False)
