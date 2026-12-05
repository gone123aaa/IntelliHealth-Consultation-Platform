"""工具注册表：agent 模式可调用的三个工具。

职责：
- 定义工具的 JSON Schema（模型看到的部分）与真实实现（程序执行的部分）。
- 把工具内部异常统一转成**文本**返回给模型，而不是抛出——让模型有机会换工具，
  而不是整轮对话崩掉。
- 每次调用同时产出证据，供执行器汇总。

主要定义：
- 数据类：ToolOutcome。
- 常量：TOOL_SPECS。
- 类：ToolBox。

工具与图谱/文献能力一一对应：`graph_template`（模板）、`nl2cypher`（生成式兜底）、
`doc_search`（文献）。三者共用 graph 模式同一套只读校验与结构白名单。

原来的 `drug_producer` 已删除（2026-12-04）：它与 `graph_template(intent=DRUG_PRODUCER)`
查的是同一条关系，两个入口只会让模型多一次选择、多花一次预算。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from contexts.medical_qa.application.followup import PageRequest
from contexts.medical_qa.application.graph_recall import GraphRecall, RecallResult
from contexts.medical_qa.domain.errors import DomainError
from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.graph.gate import REASON_UNANCHORED
from contexts.medical_qa.domain.intent.taxonomy import GRAPH_INTENTS, Intent
from contexts.medical_qa.domain.model import (
    DocumentHit,
    Entity,
    EntityLabel,
    Evidence,
    EvidenceKind,
    GraphQuery,
)
from contexts.medical_qa.domain.ports import GraphPort
from contexts.medical_qa.domain.rag.citation import document_title

logger = logging.getLogger(__name__)

_INTENT_VALUES = [intent.value for intent in GRAPH_INTENTS]

# 工具里检索用的相关性门槛，比 rag 的全局阈值高。
#
# 为什么单独一条：模型自己造的 query 往往很短（「某病 治疗 用药」），而 0.55 是按用户
# 完整问句标定的，对短 query 太松。实测「Brenneman综合征 治疗 用药」在 0.55 下把
# 《肝癌 TACE》《酒精性脑损伤》《围术期肌钙蛋白》三篇不相干的文献带进证据，
# 临时调到 0.68 后三篇全部消失、答案变成「文献检索也未找到相关片段」。
# 只挡向量路：BM25 兜底的分数量纲不同，不能套同一个数。
DOC_MIN_SCORE = 0.66


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """一次工具调用的结果。

    Attributes:
        text: 回填给模型的文本（成功是数据，失败是错误说明）。
        ok: 是否成功。
        note: 失败原因或补充说明。
        evidence: 本次调用产生的证据。
        path: 图谱路径（template / nl2cypher），供管理端统计 agent 走没走图谱。
        cypher: 本次实际执行的图谱语句（截断），供下一轮「再列 N 个」翻页复用。
    """

    text: str
    ok: bool = True
    note: str | None = None
    evidence: tuple[Evidence, ...] = ()
    path: str | None = None
    cypher: str | None = None


class RetrieverLike(Protocol):
    """检索器最小接口。"""

    def search(self, query: str, *, top_k: int | None = None) -> list[DocumentHit]:
        """执行检索。"""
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
)


class ToolBox:
    """三个工具的实现集合。

    图谱类工具（`graph_template` / `nl2cypher`）不在本文件里另写一遍取数逻辑，
    而是调同一个 `GraphRecall`：与 graph / hybrid 共用一套只读校验、结构白名单
    与结果取名规则（docs/08 §4）。

    Attributes:
        _graph: 图谱端口（用于实体是否在册的快速校验）。
        _retriever: 文献检索器。
        _recall: 图谱召回链路（可为 None，此时两个图谱工具不可用）。
        _limit: 图谱查询行数上限。
        _doc_top_k: 文献默认召回条数。
    """

    def __init__(
        self,
        graph: GraphPort,
        retriever: RetrieverLike | None = None,
        *,
        recall: GraphRecall | None = None,
        limit: int = 20,
        doc_top_k: int = 4,
    ) -> None:
        """装配工具依赖。

        Args:
            graph: 图谱端口。
            retriever: 文献检索器。
            recall: 图谱召回链路；None 表示生成式与模板查询都不可用。
            limit: 图谱查询行数上限。
            doc_top_k: 文献默认召回条数。
        """
        self._graph = graph
        self._retriever = retriever
        self._recall = recall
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
        except DomainError as exc:
            logger.info("tool %s failed: %s", name, exc.code)
            return ToolOutcome(text=f"错误：{exc.user_message}", ok=False, note=exc.code)
        except Exception as exc:  # 工具绝不能把异常抛给循环
            logger.warning("tool %s crashed: %s", name, type(exc).__name__)
            return ToolOutcome(text="错误：工具执行失败。", ok=False, note=type(exc).__name__)
        return ToolOutcome(text=f"错误：未知工具 {name}。", ok=False, note="unknown_tool")

    # --- 各工具 ---
    def page(
        self,
        request: PageRequest,
        *,
        cypher: str,
        history: Sequence[tuple[str, str]],
    ) -> RecallResult | None:
        """翻页：复用上一轮的语句换一页，不经过模型。

        「再显示 5 种」的语义是「同一查询换一页」，没有需要模型判断的东西，
        所以直接把这一页查出来返回（与 graph 模式同一条路）。

        Args:
            request: 翻页请求（offset / limit）。
            cypher: 上一轮实际执行的语句。
            history: 本次会话已有的轮次。

        Returns:
            翻页结果；无法翻页时 None，由调用方退回正常链路。
        """
        if self._recall is None or not cypher:
            return None
        return self._recall.page_saved(cypher, request, history=history)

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
        if self._recall is None:
            return ToolOutcome(text="错误：图谱查询能力不可用。", ok=False, note="no_recall")
        result = self._recall.template(intent, entity, limit)
        if result.empty:
            if not self._entity_exists(entity_name):
                return ToolOutcome(
                    text=(
                        f"图谱里没有「{entity_name}」这个实体。"
                        "先换用它的标准名或常见叫法重试 graph_template"
                        "（口语说法要换成图谱里的名字）；仍查不到再用 nl2cypher，"
                        "最后才考虑 doc_search。"
                    ),
                    ok=False,
                    note="entity_not_found",
                )
            return ToolOutcome(
                text=(
                    f"图谱中没有「{entity_name}」的{raw_intent}数据。"
                    "如果是多个候选病，可换下一个候选再查。"
                ),
                ok=True,
                note="empty",
            )
        return ToolOutcome(
            text=result.text,
            evidence=result.evidence,
            path="template",
            cypher=result.cypher,
        )

    def _nl2cypher(self, args: Mapping[str, Any]) -> ToolOutcome:
        """生成并执行只读 Cypher，并要求结果挂在实体上。

        不做资格判定（意图与实体由模型显式给出，没有「该不该生成」的判断对象），
        但做锚定校验：结果连不回实体就当不可信，把原因回填给模型让它换工具或换问法。

        Args:
            args: 含 question / entity 的参数字典。

        Returns:
            查询结果文本与图谱证据。
        """
        if self._recall is None or not self._recall.can_plan:
            return ToolOutcome(text="错误：自动查询能力不可用。", ok=False, note="no_planner")
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolOutcome(text="错误：缺少 question 参数。", ok=False, note="missing_question")
        entity_name = str(args.get("entity") or "").strip() or None
        # 没有实体就没有锚定基准，结果无法校验：让模型补上 entity 再试
        if entity_name is None:
            return ToolOutcome(
                text="错误：该工具需要 entity（图谱里的实体标准名）才能校验结果。",
                ok=False,
                note="missing_entity",
            )

        # 实体先查在不在册：不在册时「换问法」是徒劳的，得让模型换名称或换工具
        if not self._entity_exists(entity_name):
            return ToolOutcome(
                text=(
                    f"图谱里没有「{entity_name}」这个实体。"
                    "先换用它的标准名或常见叫法重试 graph_template；仍不行再用 nl2cypher。"
                ),
                ok=False,
                note="entity_not_found",
            )
        try:
            result = self._recall.natural(question, entity_name, verify_anchor=True)
        except DomainError as exc:
            # 生成的查询被校验拒了（白名单/EXPLAIN）：说清原因，让模型换工具，
            # 而不是拿改写过参数的同一句话反复试
            logger.info("nl2cypher generated query rejected: %s", exc.code)
            return ToolOutcome(
                text=(
                    f"生成的查询没通过校验（{exc.code}）：{exc.user_message} "
                    "先换一种问法重试 graph_template；确实需要文献说明时再用 doc_search。"
                ),
                ok=False,
                note=exc.code,
            )
        if result.gate == REASON_UNANCHORED:
            return ToolOutcome(
                text=f"查询结果没有挂在「{entity_name}」上，判定为不可信，已丢弃。"
                "请改用 graph_template，或换一种问法。",
                ok=False,
                note=REASON_UNANCHORED,
            )
        if result.empty:
            return ToolOutcome(text="查询成功，但图谱中没有匹配数据。", ok=True, note="empty")
        return ToolOutcome(
            text="图谱查询结果：" + result.text,
            evidence=result.evidence,
            path="nl2cypher",
            cypher=result.cypher,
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
        hits = [hit for hit in self._retriever.search(query, top_k=top_k) if _relevant_doc(hit)]
        if not hits:
            return ToolOutcome(text="没有检索到相关文献。", ok=True, note="empty")

        lines = [
            f"[{index}] {hit.chunk.source} 第{hit.chunk.page}页：{hit.chunk.text.strip()[:180]}"
            for index, hit in enumerate(hits, start=1)
        ]
        evidence = tuple(
            Evidence(
                kind=EvidenceKind.DOCUMENT,
                title=document_title(hit.chunk.title or hit.chunk.source),
                detail=f"[{index}] 第{hit.chunk.page}页",
                source=hit.chunk.source,
            )
            for index, hit in enumerate(hits, start=1)
        )
        return ToolOutcome(text="\n".join(lines), evidence=evidence)

    def _entity_exists(self, name: str) -> bool:
        """实体是否在图谱里（按 name 精确匹配）。

        一次带 LIMIT 1 的查询；名字不在册时最该告诉模型的是「换名称」，
        而不是让它拿着不存在的实体反复改写查询。

        Args:
            name: 实体标准名。

        Returns:
            True 表示图谱里存在该名字的节点；查询本身失败时按「存在」处理，
            不因为校验把工具废掉。
        """
        if not name:
            return False
        query = GraphQuery(
            cypher="MATCH (n {name: $name}) RETURN 1 AS hit LIMIT 1",
            params={"name": name},
        )
        try:
            return not self._graph.execute(query).empty
        except DomainError:
            return True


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


def _relevant_doc(hit: DocumentHit) -> bool:
    """判断一条文献命中够不够相关，供工具侧使用。

    Args:
        hit: 检索命中的文本块。

    Returns:
        True 表示保留；只挡向量路（BM25 兜底的分数量纲不同），且用工具自己的门槛。
    """
    if hit.retriever != "dense":
        return True
    return hit.score >= DOC_MIN_SCORE


def dumps_args(args: Mapping[str, Any]) -> str:
    """把参数序列化为工具调用协议需要的字符串。

    Args:
        args: 参数字典。

    Returns:
        JSON 字符串（保留中文）。
    """
    return json.dumps(dict(args), ensure_ascii=False)
