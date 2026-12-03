"""graph 模式的执行器：完整知识图谱调用。

职责：
- 用规则计划查图谱：主意图 + 并列意图 + 必要时「药品→厂商」一跳。
- 模板答不了时走 NL2Cypher 兜底，并在**执行前**做结构、参数化与返回列验证。
- 失败只报「图谱不可用/未能构造查询」，**绝不改走文献**——这是显式模式的语义。

主要定义：
- 数据类：GraphSegment（图谱段的产物，hybrid 模式复用它）。
- 常量：INSUFFICIENT_TEXT / FAILED_TEXT / NL2CYPHER_FAILED_TEXT。
- 协议：PlannerLike（NL2Cypher 生成器的最小接口）。
- 类：GraphExecutor。

设计要点：
- 与 `agent` 的唯一差别是「谁决定调用顺序」：这里由 `domain/strategy/plan.py` 的规则决定。
- `collect()` 只产图谱段、不做摘要；`run()` 在其上加摘要与最终 Answer。
  hybrid 需要"事实原文"去扩展检索，所以共用 `collect()` 而不是套 `run()`。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

from contexts.medical_qa.application.executor.base import ExecContext, LinkerLike
from contexts.medical_qa.domain.errors import (
    DomainError,
    GraphUnavailableError,
    InvalidQueryError,
    LLMUnavailableError,
)
from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.graph.formatter import format_answer
from contexts.medical_qa.domain.graph.gate import (
    REASON_RESULT_NOT_ANCHORED,
    GateDecision,
    build_anchor_probe,
    decide,
)
from contexts.medical_qa.domain.graph.schema import MEDICAL_GRAPH_SCHEMA
from contexts.medical_qa.domain.graph.summarize import summarize_or_truncate
from contexts.medical_qa.domain.graph.verification import verify_schema
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    Entity,
    Evidence,
    EvidenceKind,
    GraphQuery,
    GraphResult,
    GraphSchema,
    Question,
    Route,
)
from contexts.medical_qa.domain.ports import GraphInspectorPort, GraphPort, LLMPort
from contexts.medical_qa.domain.strategy.plan import HopSpec, plan_hops, producer_hops

logger = logging.getLogger(__name__)

INSUFFICIENT_TEXT = "知识图谱中没有找到与该问题直接相关的信息。"
FAILED_TEXT = "知识图谱暂时不可用，请稍后再试。"
NL2CYPHER_FAILED_TEXT = "未能构造出有效的图谱查询，请换一种问法。"
# 资格门槛拦下时给用户的话：承认边界，并指一条能继续走的路
GATE_BLOCKED_TEXT = "知识图谱中没有与这个问题直接对应的关系，建议换到「双路」或「文献」查看。"
ANCHOR_FAILED_TEXT = "知识图谱中没有与该问题直接相关的结果。"

# 「疾病→药品」「药品→疾病」这两个意图的结果里带药名，可继续追一跳厂商
_DRUG_INTENTS = (Intent.DISEASE_DRUG, Intent.DRUG_DISEASE)

# 结构漂移只在首次发现时记一条日志，避免每次问答都刷屏
_DRIFT_SEEN: set[str] = set()


@dataclass(frozen=True, slots=True)
class GraphSegment:
    """图谱段的产物：不含最终 Answer 的包装，供 graph 与 hybrid 共用。

    Attributes:
        text: 已格式化的图谱事实文本（多跳用换行连接）。
        evidence: 图谱证据（不带文献编号）。
        timings: 本段耗时。
        notes: 降级或说明。
        status: 本段自身的结论状态。
        intent: 主意图值。
        failed: 图谱不可用（hybrid 据此决定是否退单路）。
        path: 本段走的路（template / nl2cypher / none），写入 meta 供统计。
        gate: 资格判定结果（允许原因、拦截原因或 shadow: 前缀），被拦时非空。
    """

    text: str = ""
    evidence: tuple[Evidence, ...] = ()
    timings: dict[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    status: AnswerStatus = AnswerStatus.INSUFFICIENT
    intent: str | None = None
    failed: bool = False
    path: str = "none"
    gate: str | None = None


class SegmenterLike(Protocol):
    """hybrid 需要的图谱段最小接口。"""

    def collect(self, ctx: ExecContext) -> GraphSegment:
        """收集图谱段。"""
        ...


class PlannerLike(Protocol):
    """NL2Cypher 生成器的最小接口。"""

    def generate(
        self, question: str, *, name: str | None = None, hint: str | None = None
    ) -> GraphQuery:
        """生成一条已通过只读校验的查询。

        Args:
            question: 用户问题。
            name: 实体名，注入为 $name。
            hint: 上次失败的报错原文。

        Returns:
            查询计划。

        Raises:
            LLMUnavailableError: 模型不可用。
            InvalidQueryError: 生成结果无法通过校验。
        """
        ...


class GraphExecutor:
    """只走知识图谱的执行器。

    Attributes:
        _linker: 实体链接器。
        _classifier: 意图分类器。
        _graph: 图谱端口。
        _inspector: 结构自省与预演端口（可为 None，此时跳过 V2/V3）。
        _nl2cypher: NL2Cypher 生成器（可为 None，此时只有模板能力）。
        _llm: 大模型端口，仅用于长文摘要。
        _limit: 单跳查询行数上限。
        _max_hops: 规则跳数上限。
        _allow_nl2cypher: 是否允许 NL2Cypher 兜底。
        _max_retry: 生成失败后的重试次数。
        _gate_mode: 资格门槛模式，0=关（旧行为）、1=影子（只记录不拦）、2=开（拦截）。
    """

    def __init__(
        self,
        linker: LinkerLike,
        classifier: IntentClassifier,
        graph: GraphPort,
        *,
        inspector: GraphInspectorPort | None = None,
        nl2cypher: PlannerLike | None = None,
        llm: LLMPort | None = None,
        limit: int = 20,
        max_hops: int = 4,
        allow_nl2cypher: bool = True,
        max_retry: int = 1,
        gate_mode: int = 1,
    ) -> None:
        """装配执行器依赖。

        Args:
            linker: 实体链接器。
            classifier: 意图分类器。
            graph: 图谱端口。
            inspector: 结构自省端口，None 表示不做 schema 白名单与 EXPLAIN 预演。
            nl2cypher: 生成器，None 表示没有兜底能力。
            llm: 大模型端口，仅用于摘要。
            limit: 单跳查询行数上限。
            max_hops: 规则跳数上限。
            allow_nl2cypher: 是否启用兜底。
            max_retry: 生成失败后的重试次数，内部会夹到 0~1。
            gate_mode: 资格门槛模式，0 关 / 1 影子 / 2 开；默认影子，先观察再拦。
        """
        self._linker = linker
        self._classifier = classifier
        self._graph = graph
        self._inspector = inspector
        self._nl2cypher = nl2cypher
        self._llm = llm
        self._limit = limit
        self._max_hops = max_hops
        self._allow_nl2cypher = allow_nl2cypher and nl2cypher is not None
        self._max_retry = max(0, min(int(max_retry), 1))
        self._gate_mode = max(0, min(int(gate_mode), 2))

    def apply_overrides(self, *, gate_mode: int | None = None) -> None:
        """在线更新资格门槛模式（管理端配置热改）。

        Args:
            gate_mode: 0 关 / 1 影子 / 2 开；None 表示不改。
        """
        if gate_mode is not None:
            self._gate_mode = max(0, min(int(gate_mode), 2))

    # --- 对外 ---
    def run(self, ctx: ExecContext) -> Answer:
        """执行一次图谱问答（图谱段 + 可选摘要 + 统一包装）。

        Args:
            ctx: 执行上下文（文本已通过安全与寒暄拦截）。

        Returns:
            只含图谱证据的 Answer；失败时返回 error / insufficient。
        """
        segment = self.collect(ctx)
        text = segment.text
        timings = dict(segment.timings)
        if segment.status is AnswerStatus.OK and self._llm is not None:
            started = time.perf_counter()
            text = summarize_or_truncate(self._llm, ctx.text, text)
            compose_ms = _ms(started)
            if compose_ms > 0:
                timings["compose"] = compose_ms

        return Answer(
            text=text,
            status=segment.status,
            intent=segment.intent,
            route=Route.GRAPH,
            evidence=segment.evidence,
            disclaimer=DISCLAIMER,
            degraded=segment.failed,
            mode=ctx.mode.value,
            timings=timings,
            notes=segment.notes,
            graph_path=segment.path,
            gate=segment.gate,
        )

    def collect(self, ctx: ExecContext) -> GraphSegment:
        """只收集图谱段，不摘要、不包装 Answer。

        Args:
            ctx: 执行上下文。

        Returns:
            图谱段；失败时 `failed=True` 且 text 为错误文案。
        """
        timings: dict[str, int] = {}
        notes: list[str] = []

        started = time.perf_counter()
        try:
            question = Question(original=ctx.text)
            question = question.with_entities(self._linker.link(question.normalized))
            classification = self._classifier.classify(question)
        except DomainError as exc:
            logger.warning("graph mode linking failed: %s", exc.code)
            return self._failed(timings, "实体链接不可用")
        timings["link"] = _ms(started)

        hops = plan_hops(
            classification.intent,
            classification.alternates,
            question.entities,
            max_hops=self._max_hops,
        )

        facts: list[tuple[HopSpec, GraphResult]] = []
        drug_names: list[str] = []
        started = time.perf_counter()
        for hop in hops:
            try:
                result = self._graph.execute(build_query(hop.intent, hop.entity, limit=self._limit))
            except GraphUnavailableError as exc:
                logger.warning("graph mode query failed: %s", exc.detail)
                return self._failed(timings, "知识图谱查询失败")
            if result.empty:
                continue
            facts.append((hop, result))
            if hop.intent in _DRUG_INTENTS:
                drug_names.extend(str(row.get("name")) for row in result.rows if row.get("name"))
            if len(facts) >= self._max_hops:
                break

        # 规则多跳：只在问题真的问到厂家时才补这一跳
        if classification.signals.get("needs_producer"):
            for hop in producer_hops(drug_names):
                try:
                    result = self._graph.execute(
                        build_query(hop.intent, hop.entity, limit=self._limit)
                    )
                except GraphUnavailableError:
                    break
                if not result.empty:
                    facts.append((hop, result))
        timings["graph"] = _ms(started)

        if facts:
            return self._template_segment(facts, timings, notes, classification.intent.value)

        # 模板没答上来：先判资格，再决定要不要交给 NL2Cypher（docs/08 §5.3）
        if not self._allow_nl2cypher:
            return GraphSegment(
                text=INSUFFICIENT_TEXT,
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.INSUFFICIENT,
                intent=classification.intent.value,
            )
        decision = decide(classification.intent, question.entities)
        if self._gate_mode == 2 and not decision.allowed:
            logger.info("graph gate blocked: %s", decision.reason)
            return GraphSegment(
                text=GATE_BLOCKED_TEXT,
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.INSUFFICIENT,
                intent=classification.intent.value,
                path="none",
                gate=decision.reason,
            )
        return self._nl2cypher_segment(
            ctx, question, timings, notes, classification.intent.value, decision
        )

    # --- 模板路径 ---
    def _template_segment(
        self,
        facts: list[tuple[HopSpec, GraphResult]],
        timings: dict[str, int],
        notes: list[str],
        intent_value: str,
    ) -> GraphSegment:
        """把模板查询结果整理成图谱段。

        Args:
            facts: 每跳的意图与结果。
            timings: 已累计的耗时。
            notes: 已有说明。
            intent_value: 主意图值。

        Returns:
            图谱段。
        """
        parts: list[str] = []
        misses: list[str] = []
        evidence: list[Evidence] = []
        for hop, result in facts:
            formatted = format_answer(hop.intent, hop.entity, result)
            # 状态以 format_answer 的结论为准：属性为空时它给的是「没找到」文案 + insufficient，
            # 不能再因为「文本非空」把它算成成功（否则用户看到没找到、徽标却是正常）
            if formatted.status is AnswerStatus.OK:
                parts.append(formatted.text)
            elif formatted.text:
                misses.append(formatted.text)
            evidence.append(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=hop.entity.name,
                    detail=SPECS[hop.intent].label_cn,
                )
            )

        answered = bool(parts)
        text = "\n".join(parts if answered else misses).strip()
        return GraphSegment(
            text=text or INSUFFICIENT_TEXT,
            evidence=tuple(evidence),
            timings=timings,
            notes=tuple(notes),
            status=AnswerStatus.OK if answered else AnswerStatus.INSUFFICIENT,
            intent=intent_value,
            path="template",
        )

    # --- NL2Cypher 路径 ---
    def _nl2cypher_segment(
        self,
        ctx: ExecContext,
        question: Question,
        timings: dict[str, int],
        notes: list[str],
        intent_value: str,
        decision: GateDecision,
    ) -> GraphSegment:
        """生成并执行 NL2Cypher，失败时按上限重试。

        Args:
            ctx: 执行上下文。
            question: 已链接实体的问题。
            timings: 已累计的耗时。
            notes: 已有说明。
            intent_value: 主意图值。
            decision: 资格判定；影子模式下即使被拦也继续执行，只记录结论。

        Returns:
            图谱段。
        """
        name = question.entities[0].name if question.entities else None
        schema = self._schema(notes)
        started = time.perf_counter()
        last_error: str | None = None

        for _attempt in range(1 + self._max_retry):
            try:
                query = self._nl2cypher.generate(ctx.text, name=name, hint=last_error)
                verify_schema(query.cypher, schema)
                if self._inspector is not None:
                    self._inspector.explain(query)
                result = self._graph.execute(query)
            except GraphUnavailableError as exc:
                logger.warning("nl2cypher execution failed: %s", exc.detail)
                return self._failed(timings, "知识图谱查询失败")
            except (InvalidQueryError, LLMUnavailableError) as exc:
                last_error = exc.detail or exc.user_message
                logger.info("nl2cypher attempt rejected: %s", last_error)
                continue

            timings["graph"] = _ms(started)
            # 影子模式下被拦的问题仍然执行，只是把结论写进 gate，供灰度期统计。
            # 判定原因优先于锚定结果：先回答「该不该生成」，再回答「生成得对不对」。
            if decision.allowed:
                gate_value: str | None = decision.reason
            elif self._gate_mode == 1:
                gate_value = f"shadow:{decision.reason}"
            else:
                gate_value = None
            if result.empty:
                return GraphSegment(
                    text=INSUFFICIENT_TEXT,
                    timings=timings,
                    notes=tuple(notes),
                    status=AnswerStatus.INSUFFICIENT,
                    intent=intent_value,
                    path="nl2cypher",
                    gate=gate_value,
                )
            names = [
                str(row.get("name") or row.get("title"))
                for row in result.rows
                if row.get("name") or row.get("title")
            ]
            if self._gate_mode >= 1 and names:
                verify_started = time.perf_counter()
                anchored = self._anchored(decision.anchors, names)
                # 0 毫秒也是有意义的观测值：阶段耗时里保留这一项
                timings["verify"] = _ms(verify_started)
                if not anchored:
                    if self._gate_mode == 2:
                        logger.info("graph gate rejected unanchored result")
                        notes.append("自动生成的查询结果没有挂在实体上，已丢弃")
                        return GraphSegment(
                            text=ANCHOR_FAILED_TEXT,
                            timings=timings,
                            notes=tuple(notes),
                            status=AnswerStatus.INSUFFICIENT,
                            intent=intent_value,
                            path="nl2cypher",
                            gate=REASON_RESULT_NOT_ANCHORED,
                        )
                    # 影子模式：只有「本来就该放行」的问题才记成锚定失败，
                    # 否则会把「该不该生成」的结论盖掉，灰度统计就失真了
                    if decision.allowed:
                        gate_value = f"shadow:{REASON_RESULT_NOT_ANCHORED}"
            notes.append("该问题由自动生成的图谱查询回答")
            return GraphSegment(
                text=f"根据知识图谱：{'、'.join(names)}。",
                evidence=(
                    Evidence(
                        kind=EvidenceKind.GRAPH,
                        title=name or "知识图谱",
                        detail="自动生成的图谱查询",
                    ),
                ),
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.OK,
                intent=intent_value,
                path="nl2cypher",
                gate=gate_value,
            )

        timings["graph"] = _ms(started)
        return GraphSegment(
            text=NL2CYPHER_FAILED_TEXT,
            timings=timings,
            notes=tuple(notes),
            status=AnswerStatus.INSUFFICIENT,
            intent=intent_value,
            path="nl2cypher",
            gate=decision.reason
            if decision.allowed
            else (f"shadow:{decision.reason}" if self._gate_mode == 1 else None),
        )

    def _anchored(self, anchors: Sequence[Entity], names: Sequence[str]) -> bool:
        """校验结果是否挂在每个锚点上（R3）。

        Args:
            anchors: 锚点实体；为空说明没有可校验的基准。
            names: 生成查询返回的名称列表。

        Returns:
            True 表示每个锚点都至少连上一个结果；查询失败按未锚定处理。
        """
        if not anchors or not names:
            return False
        for anchor in anchors:
            try:
                result = self._graph.execute(build_anchor_probe(anchor, names))
            except (GraphUnavailableError, DomainError):
                logger.warning("anchor probe failed: %s", anchor.name)
                return False
            hit = result.rows[0].get("hit") if result.rows else 0
            if not hit:
                return False
        return True

    def _schema(self, notes: list[str]) -> GraphSchema:
        """读取结构白名单，并与静态声明比对漂移。

        Args:
            notes: 用于追加降级说明的列表。

        Returns:
            结构快照；失败时为空 GraphSchema（验证会跳过标签白名单）。
        """
        if self._inspector is None:
            return GraphSchema()
        try:
            actual = self._inspector.schema()
        except GraphUnavailableError:
            notes.append("图谱结构信息不可用，已跳过结构校验")
            return GraphSchema()
        # 声明是提示词与白名单的真相，运行时只用来发现「库变了」
        for missing in MEDICAL_GRAPH_SCHEMA.drift(actual):
            if missing not in _DRIFT_SEEN:
                _DRIFT_SEEN.add(missing)
                logger.warning("graph schema drift: missing %s", missing)
        return actual

    def _failed(self, timings: dict[str, int], note: str) -> GraphSegment:
        """构造一段"图谱不可用"的结果。

        Args:
            timings: 已累计耗时。
            note: 说明。

        Returns:
            `failed=True` 的图谱段。
        """
        return GraphSegment(
            text=FAILED_TEXT,
            timings=dict(timings),
            notes=(note,),
            status=AnswerStatus.ERROR,
            failed=True,
        )


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: perf_counter 起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)
