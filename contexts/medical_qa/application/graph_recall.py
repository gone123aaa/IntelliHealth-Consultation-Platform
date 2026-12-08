"""图谱召回：把问题变成图谱事实的唯一链路。

职责：
- 实体链接 → 规则意图 → 跳数计划 → 模板查询 → 资格判定 → NL2Cypher 兜底 → 锚定校验。
- 产出 `RecallResult`（文本、证据、耗时、路径、门槛结论），摘要与最终包装交给执行器。

三个调用方共用这一份实现：
1. `graph` 模式：`recall()` 取整题事实，再由执行器摘要、包装成 `Answer`。
2. `hybrid` 的图谱段：同一份 `recall()`，不摘要（融合前要原文）。
3. `agent` 的图谱工具：`template()` / `natural()` 单发查询，工具参数由模型显式给出。

主要定义：
- 数据类：RecallResult。
- 常量：各失败文案。
- 协议：PlannerLike。
- 类：GraphRecall。

设计取舍（docs/08 §4、§5）：
- 召回只管「拿到事实」：拿不到时明确说没拿到（或不可用），**绝不改走文献**——显式模式的
  语义就是数据源可预期，跨路降级会让「图谱答不上来」变成「看起来答上来了」。
- 资格门槛与锚定校验只在 `recall()` 上：工具入口的意图与实体由模型直接给出，没有
  「该不该生成」的判断对象。
- 重试策略留在调用方：整题召回失败一次再试一次，工具调用失败直接把原因回填给模型。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence

from contexts.medical_qa.application.followup import MAX_PAGE, PageRequest
from contexts.medical_qa.domain.errors import (
    DomainError,
    GraphUnavailableError,
    InvalidQueryError,
    LLMUnavailableError,
)
from contexts.medical_qa.domain.graph.cypher import build_count, build_query
from contexts.medical_qa.domain.graph.formatter import (
    MAX_ITEMS,
    display_limit,
    format_answer,
    relation_sentence,
)
from contexts.medical_qa.domain.graph.gate import (
    REASON_UNANCHORED,
    GateDecision,
    build_anchor_probe,
    build_name_probe,
    decide,
)
from contexts.medical_qa.domain.graph.schema import MEDICAL_GRAPH_SCHEMA, DriftTracker
from contexts.medical_qa.domain.graph.verification import verify_schema
from contexts.medical_qa.domain.graph.validator import effective_limit, page, set_limit
from contexts.medical_qa.domain.intent.classifier import Classification, IntentClassifier
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import (
    AnswerStatus,
    Entity,
    Evidence,
    EvidenceKind,
    GraphQuery,
    GraphResult,
    GraphSchema,
    Question,
)
from contexts.medical_qa.domain.ports import GraphInspectorPort, GraphPort
from contexts.medical_qa.domain.strategy.plan import HopSpec, plan_hops, producer_hops

if TYPE_CHECKING:  # 只在类型检查时引入，避免 application.executor 包与召回模块循环导入
    from contexts.medical_qa.application.executor.base import ExecContext, LinkerLike

logger = logging.getLogger(__name__)

INSUFFICIENT_TEXT = "知识图谱中没有找到与该问题直接相关的信息。"
FAILED_TEXT = "知识图谱暂时不可用，请稍后再试。"
NL2CYPHER_FAILED_TEXT = "未能构造出有效的图谱查询，请换一种问法。"
# 资格门槛拦下时给用户的话：承认边界，并指一条能继续走的路
GATE_BLOCKED_TEXT = "知识图谱中没有与这个问题直接对应的关系，建议换到「双路」或「文献」查看。"
# 锚定复核失败时的说明：结果照给，但告诉用户「没能在图谱里复核到」
UNANCHORED_NOTE = "生成的结果没能在图谱里回溯到问题中的实体，仅供参考"
# 查空时给出了「图里叫别的名字」的提示
EMPTY_HINT_NOTE = "图谱里没有这个词，已给出图谱里的相近叫法"
ANCHOR_FAILED_TEXT = "知识图谱中没有与该问题直接相关的结果。"

# 「疾病→药品」「药品→疾病」这两个意图的结果里带药名，可继续追一跳厂商
_DRUG_INTENTS = (Intent.DISEASE_DRUG, Intent.DRUG_DISEASE)

# 生成式查询回显的上限：够看清查询结构，又不至于把响应撑大
CYPHER_ECHO_LIMIT = 500

# 截断探测：把生成的语句 LIMIT 抬到这个值重跑一次，用来数总共多少条。
# 1001 条名字约 10KB，只在真的顶到上限时才付这个代价。
COUNT_PROBE_LIMIT = 2000


class PlannerLike(Protocol):
    """NL2Cypher 生成器的最小接口。"""

    def generate(
        self,
        question: str,
        *,
        name: str | None = None,
        names: Sequence[str] = (),
        hint: str | None = None,
    ) -> GraphQuery:
        """生成一条已通过只读校验的查询。

        Args:
            question: 用户问题。
            name: 单个实体名（旧调用方），注入为 $name。
            names: 本轮全部实体名，注入为 $name1…$nameK。
            hint: 上次失败的报错原文。

        Returns:
            查询计划。

        Raises:
            LLMUnavailableError: 模型不可用。
            InvalidQueryError: 生成结果无法通过校验。
        """
        ...


@dataclass(frozen=True, slots=True)
class RecallResult:
    """一次图谱召回的产物（不含最终 Answer 的包装）。

    Attributes:
        text: 已格式化的图谱事实文本（多跳用换行连接）。
        evidence: 图谱证据（不带文献编号）。
        timings: 本段耗时。
        notes: 降级或说明。
        status: 本段自身的结论状态。
        intent: 主意图值。
        failed: 图谱不可用（hybrid 据此决定是否退单路）。
        path: 本段走的路（template / nl2cypher / page / none），写入 meta 供统计。
        gate: 资格判定结果（允许原因、拦截原因或 shadow: 前缀），被拦时非空。
        empty: 查询本身没取到任何行（单发入口用它给调用方不同的文案）。
        cypher: 实际执行的生成式查询（截断 500 字），供前端折叠回显。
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
    empty: bool = False
    cypher: str | None = None


class SegmenterLike(Protocol):
    """hybrid 需要的图谱段最小接口。"""

    def collect(self, ctx: "ExecContext") -> "RecallResult":
        """收集图谱段。"""
        ...


class GraphRecall:
    """图谱召回链路。

    Attributes:
        _linker: 实体链接器（整题召回用；工具入口不需要）。
        _classifier: 意图分类器（同上）。
        _graph: 图谱端口。
        _inspector: 结构自省与预演端口（可为 None，此时跳过结构白名单与 EXPLAIN）。
        _planner: NL2Cypher 生成器（可为 None，此时只有模板能力）。
        _limit: 单跳查询行数上限。
        _max_hops: 规则跳数上限。
        _max_retry: 生成失败后的重试次数（0~1），仅整题召回使用。
        _gate_mode: 资格门槛模式，0=关（旧行为）、1=影子（只记录不拦）、2=开（拦截）。
        _drift: 结构漂移记录器（替换语义，只报新出现的缺失）。
    """

    def __init__(
        self,
        graph: GraphPort,
        *,
        linker: LinkerLike | None = None,
        classifier: IntentClassifier | None = None,
        inspector: GraphInspectorPort | None = None,
        planner: PlannerLike | None = None,
        limit: int = 20,
        max_hops: int = 4,
        max_retry: int = 1,
        gate_mode: int = 1,
    ) -> None:
        """装配召回依赖。

        Args:
            graph: 图谱端口。
            linker: 实体链接器；只用 `template()` / `natural()` 时可为 None。
            classifier: 意图分类器；同上。
            inspector: 结构自省端口，None 表示不做白名单与预演。
            planner: NL2Cypher 生成器，None 表示没有生成能力。
            limit: 单跳查询行数上限。
            max_hops: 规则跳数上限。
            max_retry: 生成失败后的重试次数，内部夹到 0~1。
            gate_mode: 资格门槛模式，0 关 / 1 影子 / 2 开；默认影子，先观察再拦。
        """
        self._graph = graph
        self._linker = linker
        self._classifier = classifier
        self._inspector = inspector
        self._planner = planner
        self._limit = limit
        self._max_hops = max_hops
        self._max_retry = max(0, min(int(max_retry), 1))
        self._gate_mode = max(0, min(int(gate_mode), 2))
        self._drift = DriftTracker()

    @property
    def can_plan(self) -> bool:
        """是否具备生成式查询能力（`planner` 已注入）。"""
        return self._planner is not None

    def apply_overrides(self, *, gate_mode: int | None = None) -> None:
        """在线更新资格门槛模式（管理端配置热改）。

        Args:
            gate_mode: 0 关 / 1 影子 / 2 开；None 表示不改。
        """
        if gate_mode is not None:
            self._gate_mode = max(0, min(int(gate_mode), 2))

    # --- 入口一：整题召回（graph 模式、hybrid 的图谱段） ---
    def recall(self, ctx: ExecContext, *, allow_nl2cypher: bool = True) -> RecallResult:
        """把一个问题召回成图谱事实：先生成，生成不出来再退回模板。

        顺序在 2026-12 反转：模板只管「确定性的固定问法」，覆盖窄且句式死；
        生成能应付组合问法。代价是每条问题多一次模型调用，因此门槛前移到生成之前，
        被拦的问题直接走模板，不再白等一次调用。

        Args:
            ctx: 执行上下文。
            allow_nl2cypher: 该调用方是否允许生成式兜底（graph / hybrid 各有一份开关）。

        Returns:
            召回结果；失败时 `failed=True`，两条路都没命中时 `insufficient`。

        Raises:
            RuntimeError: 未注入 linker / classifier 却调用整题召回。
        """
        if self._linker is None or self._classifier is None:
            raise RuntimeError("整题召回需要 linker 与 classifier；工具入口请用 template()/natural()")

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

        # ① 生成优先：判定结论只写进 meta，不再决定要不要生成。
        #    「该不该生成」比「生成一次」贵得多——门禁前移时，比较题 26 ms 就被拦死，
        #    而那正是生成最能发挥的地方（docs/08 §13.17）。
        decision = decide(classification.intent, question.entities)
        generated: RecallResult | None = None
        if allow_nl2cypher and self.can_plan:
            generated = self._nl2cypher_segment(
                ctx, question, timings, notes, classification.intent.value, decision
            )
            if generated.status is AnswerStatus.OK:
                return generated
        else:
            notes.append("未启用生成式查询，直接走模板")

        # ② 模板兜底：规则多跳，一跳都没数据时返回 None
        try:
            template = self._template_recall(question, classification, timings, notes)
        except GraphUnavailableError as exc:
            logger.warning("graph mode query failed: %s", exc.detail)
            return self._failed(timings, "知识图谱查询失败")
        if template is not None:
            # 别名兜住的题要说清楚：用户问「发热」、答案里写「发烧」，不说明就是莫名其妙
            aliased = _alias_notes(question.entities)
            if aliased:
                template = replace(template, notes=tuple(template.notes) + tuple(aliased))
            # 模板答了也把判定结论带上：日志里要能看出「这题本来被判为超范围」
            return replace(template, gate=self._gate_value(decision))

        # ③ 两条路都没结果：优先回报生成段的具体结论（锚定失败 / 构造失败），
        #    那比一句笼统的「没找到」更能说明问题；生成只是「查空」时才用统一文案
        if not decision.allowed and self._gate_mode == 2:
            return RecallResult(
                text=GATE_BLOCKED_TEXT,
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.INSUFFICIENT,
                intent=classification.intent.value,
                path="none",
                gate=decision.reason,
            )
        if generated is not None and generated.text and not generated.empty:
            return replace(generated, timings=timings, notes=tuple(notes))
        return RecallResult(
            text=INSUFFICIENT_TEXT,
            timings=timings,
            notes=tuple(notes),
            status=AnswerStatus.INSUFFICIENT,
            intent=classification.intent.value,
            gate=self._gate_value(decision),
            cypher=generated.cypher if generated is not None else None,
        )

    def _empty_hint(self, cypher: str) -> str | None:
        """查空时给一句「图谱里叫别的名字」的提示。

        只提示、不自动改查询重跑：把用户问的词悄悄换掉，比查空更糟。真正的词形
        差异（发热 / 发烧）没有任何共同子串，模糊匹配找不到，只能靠别名词典。

        Args:
            cypher: 实际执行的生成式查询。

        Returns:
            一句提示；没有可用的相近叫法时返回 None。
        """
        suggest = getattr(self._linker, "suggest", None)
        if not callable(suggest):
            return None
        try:
            pairs = suggest(_literal_terms(cypher))
        except DomainError:
            logger.warning("entity suggestion failed")
            return None
        if not pairs:
            return None
        spoken, canonical = pairs[0]
        return (
            f"知识图谱里没有「{spoken}」这个实体，图谱里叫「{canonical}」，"
            f"可以按这个叫法再问一次。"
        )

    def _resume_from_history(
        self, history: Sequence[tuple[str, str]]
    ) -> tuple[str | None, str]:
        """从历史里找最近一句能链出实体的话，恢复 `$name` 与句式。

        翻到第三页时，上一句是「再列 30 个」，本身没有实体；要一路往回找到最初
        那句「哪些病的症状是腹痛」，否则参数恢复不了、翻页直接失败。

        Args:
            history: 本次会话已有的轮次，按时间正序。

        Returns:
            (实体名或 None, 该句的主意图值或空串)。
        """
        assert self._linker is not None and self._classifier is not None
        for role, text in reversed(list(history)):
            if role != "user" or not (text or "").strip():
                continue
            try:
                question = Question(original=text)
                question = question.with_entities(self._linker.link(question.normalized))
                classification = self._classifier.classify(question)
            except (DomainError, ValueError):
                continue
            if question.entities:
                return question.entities[0].name, classification.intent.value
        return None, ""

    def _probe_total(self, query: GraphQuery) -> int | None:
        """把同一语句的 LIMIT 抬高再跑一次，拿到精确行数。

        Args:
            query: 已经执行过的生成式查询。

        Returns:
            总行数；查询失败或失败到顶时返回 None。
        """
        probe = replace(
            query,
            cypher=set_limit(
                query.cypher, COUNT_PROBE_LIMIT, max_limit=COUNT_PROBE_LIMIT
            ),
            max_limit=COUNT_PROBE_LIMIT,
        )
        try:
            result = self._graph.execute(probe)
        except GraphUnavailableError:
            logger.warning("count probe failed")
            return None
        return len(result.rows)

    def _phrased_text(
        self,
        intent_value: str,
        name: str | None,
        names: Sequence[str],
        cypher: str,
        count: int | None = None,
    ) -> str:
        """按主意图的句式组句；生成查询与意图不符时退回通用句式。

        生成路径以前只会说「根据知识图谱：A、B、C。」，把「高血压的常见症状包括」
        这类意图化措辞丢了。这里复用模板的句式，但只在生成的 Cypher 里确实出现
        该意图的关系类型时才用——条件一改，句式就可能说错话，宁可退回通用句。

        Args:
            intent_value: 主意图值。
            name: 查询主体实体名，可能为空。
            names: 结果名称列表。
            cypher: 实际执行的生成式查询。
            count: 命中总数；只在没有截断时等于 `len(names)`，传 None 表示不报数。

        Returns:
            一句中文结论。
        """
        joined = "、".join(names)
        # 交集题：语句里写了两个以上的实体名，句式要能把「同时满足」说出来，
        # 否则答案会变成「症状『腹痛』相关的疾病」，把第二条件整个丢掉
        terms = _literal_terms(cypher)
        if len(terms) >= 2:
            conditions = "」「".join(terms[:3])
            # 结果就是问句里那几个实体本身：语句成立，但图谱没有可比较的属性，
            # 照实说，别把它包装成「查到了两个病」
            if set(names) <= set(terms):
                return (
                    f"图谱里没有可用于比较「{conditions}」的属性，"
                    f"只能确认这几个实体本身：{joined}。"
                )
            total = f"共 {count} 种" if count is not None else ""
            return f"同时满足「{conditions}」的疾病{total}：{joined}。"
        try:
            intent = Intent(intent_value)
        except ValueError:
            return f"根据知识图谱：{joined}。"
        spec = SPECS.get(intent)
        if name and spec is not None and any(rel in cypher for rel in spec.relations):
            sentence = relation_sentence(spec.intent, name, joined)
            if sentence:
                return sentence
        return f"根据知识图谱：{joined}。"

    def _gate_value(self, decision: GateDecision) -> str | None:
        """把判定结果写成 meta 里的 gate 字段。

        Args:
            decision: 资格判定结果。

        Returns:
            判定原因；影子模式下带 `shadow:` 前缀；关掉门槛时为 None。
        """
        if self._gate_mode == 0:
            return None
        if self._gate_mode == 1:
            return f"shadow:{decision.reason}"
        return decision.reason

    def _template_recall(
        self,
        question: Question,
        classification: Classification,
        timings: dict[str, int],
        notes: list[str],
    ) -> RecallResult | None:
        """按规则多跳查模板，作为生成失败后的兜底。

        Args:
            question: 已链接实体的问句。
            classification: 意图分类结果。
            timings: 阶段耗时（原地累加）。
            notes: 说明信息（原地追加）。

        Returns:
            召回结果；所有跳都为空时返回 None，由调用方收尾。

        Raises:
            GraphUnavailableError: 图谱不可用，由调用方转成失败结果。
        """
        hops = plan_hops(
            classification.intent,
            classification.alternates,
            question.entities,
            max_hops=self._max_hops,
        )

        facts: list[tuple[HopSpec, GraphResult]] = []
        totals: dict[tuple[str, str], int] = {}
        drug_names: list[str] = []
        started = time.perf_counter()
        for hop in hops:
            result = self._graph.execute(build_query(hop.intent, hop.entity, limit=self._limit))
            if result.empty:
                continue
            facts.append((hop, result))
            self._note_total(hop, result, totals)
            if hop.intent in _DRUG_INTENTS:
                drug_names.extend(_names(result))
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
        # 生成段可能已经写过 graph，这里累加而不是覆盖
        timings["graph"] = timings.get("graph", 0) + _ms(started)

        if not facts:
            return None
        return self._template_segment(
            facts, totals, timings, notes, classification.intent.value
        )

    def _note_total(
        self,
        hop: HopSpec,
        result: GraphResult,
        totals: dict[tuple[str, str], int],
    ) -> None:
        """取数顶到上限时，另查一次真实总数。

        只在真的被截断时才付这次查询：绝大多数固定问答一行都不用多查。

        Args:
            hop: 本跳意图与实体。
            result: 本跳的查询结果。
            totals: 原地写入的「跳 → 总数」表。
        """
        if len(result.rows) < self._limit:
            return
        total = self._count(hop)
        if total is not None:
            totals[hop.key] = total

    def _count(self, hop: HopSpec) -> int | None:
        """查某跳关系的真实总条数。

        Args:
            hop: 本跳意图与实体。

        Returns:
            总条数；意图没有计数查询或查询失败时返回 None。
        """
        query = build_count(hop.intent, hop.entity)
        if query is None:
            return None
        try:
            result = self._graph.execute(query)
        except GraphUnavailableError:
            return None
        if not result.rows:
            return None
        value = result.rows[0].get("total")
        if isinstance(value, (int, float)):
            return int(value)
        return None

    # --- 入口四：追问翻页（复用上一轮的语句） ---
    def page_saved(
        self,
        cypher: str,
        request: PageRequest,
        *,
        history: Sequence[tuple[str, str]],
    ) -> RecallResult | None:
        """把上一轮执行过的语句翻到下一页。

        翻页不是新问题：不调改写、不调生成，只换 SKIP/LIMIT。`$name` 的值从历史里
        最近一句能链出实体的话恢复——语句里存的是占位符，参数没有落库。

        Args:
            cypher: 上一轮实际执行的语句。
            request: 翻页请求（offset / limit）。
            history: 本次会话已有的轮次，`(role, text)`，按时间正序。

        Returns:
            翻页结果；无法翻页（缺依赖、参数恢复不了、语句不过校验）时返回 None，
            由调用方退回正常链路。
        """
        if self._linker is None or self._classifier is None:
            return None
        name, intent_value = self._resume_from_history(history)
        params: dict[str, object] = {}
        if "$name" in cypher:
            if not name:
                return None
            params["name"] = name
        params: dict[str, object] = {}
        if "$name" in cypher:
            if not name:
                return None
            params["name"] = name

        notes: list[str] = []
        try:
            paged = page(cypher, request.offset, request.limit, max_limit=MAX_PAGE)
        except DomainError:
            return None
        query = GraphQuery(cypher=paged, params=params, intent="PAGE", max_limit=MAX_PAGE)

        # 复用旧语句也要过一遍校验链：它只是「上一轮跑过」，不是「这一轮一定合法」
        schema = self._schema(notes)
        try:
            verify_schema(paged, schema)
            if self._inspector is not None:
                self._inspector.explain(query)
        except (InvalidQueryError, GraphUnavailableError) as exc:
            logger.info("stored cypher not reusable for paging: %s", type(exc).__name__)
            return None

        started = time.perf_counter()
        try:
            result = self._graph.execute(query)
        except GraphUnavailableError as exc:
            logger.warning("paging query failed: %s", exc.detail)
            return self._failed({"graph": _ms(started)}, "知识图谱查询失败")
        timings = {"graph": _ms(started)}

        # 总数要用「不带 SKIP」的语句数：翻页语句带 SKIP 30 会少算 30 条
        # （第一版就踩了这个：第 3 页报「共 971 种」）
        try:
            counter = page(cypher, 0, COUNT_PROBE_LIMIT, max_limit=COUNT_PROBE_LIMIT)
        except DomainError:
            counter = cypher
        total = self._probe_total(
            GraphQuery(cypher=counter, params=params, max_limit=COUNT_PROBE_LIMIT)
        )
        names = _names(result)
        head = request.offset + 1

        if not names:
            text = f"已经列到 {total} 条，没有更多了。" if total else "没有更多了。"
            return RecallResult(
                text=text,
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.OK,
                intent=intent_value,
                path="page",
                cypher=_clip(paged),
            )

        tail = request.offset + len(names)
        if total is not None:
            span = f"第 {head}–{tail} 条，共 {total} 种"
            if total > tail:
                span += f"，还有 {total - tail} 条"
        else:
            span = f"第 {head}–{tail} 条"
        sentence = self._phrased_text(intent_value, name, names, cypher)
        return RecallResult(
            text=f"{sentence.rstrip('。')}（{span}）。",
            evidence=(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=name or "知识图谱",
                    detail=f"上一轮查询翻页（{span}）",
                ),
            ),
            timings=timings,
            notes=tuple(notes),
            status=AnswerStatus.OK,
            intent=intent_value,
            path="page",
            # 存下这一页的语句（含 SKIP），下一次「再列」才能算出下一页从哪开始
            cypher=_clip(paged),
        )

    # --- 入口二：单发模板查询（agent 的 graph_template 工具） ---
    def template(
        self, intent: Intent, entity: Entity, limit: int | None = None
    ) -> RecallResult:
        """按预定义关系查一跳，返回格式化文本与证据。

        Args:
            intent: 图谱意图。
            entity: 主体实体。
            limit: 行数上限，None 用召回默认值。

        Returns:
            召回结果；`empty=True` 表示图谱里没有这条关系的数据。

        Raises:
            GraphUnavailableError: 图谱不可用，由调用方转成文本。
        """
        started = time.perf_counter()
        result = self._graph.execute(build_query(intent, entity, limit=limit or self._limit))
        timings = {"graph": _ms(started)}
        if result.empty:
            return RecallResult(timings=timings, intent=intent.value, path="template", empty=True)
        formatted = format_answer(intent, entity, result)
        return RecallResult(
            text=formatted.text,
            evidence=(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=entity.name,
                    detail=SPECS[intent].label_cn,
                ),
            ),
            timings=timings,
            status=formatted.status,
            intent=intent.value,
            path="template",
        )

    # --- 入口三：单发生成式查询（agent 的 nl2cypher 工具） ---
    def natural(
        self, question: str, name: str | None = None, *, verify_anchor: bool = False
    ) -> RecallResult:
        """生成一条只读 Cypher 并执行，返回命中的名称。

        不判资格、不重试：意图与实体由模型显式给出，失败原因直接回填给模型让它
        换一种问法，比让程序替它重试更有效。

        `verify_anchor=True` 时做锚定校验（R3）：结果必须沿一跳连回 `name`，
        连不上就丢弃并置 `gate=unanchored`——agent 无法预判「该不该生成」，
        但可以拒绝「生成得不对」的结果。

        Args:
            question: 要查询的自然语言问题。
            name: 实体标准名，仅用于锚定校验（生成器自己从问句里取实体名）。
            verify_anchor: 是否要求结果挂在 `name` 上（agent 工具传 True）。

        Returns:
            召回结果；`empty=True` 表示查询成立但没命中。

        Raises:
            GraphUnavailableError: 图谱不可用。
            InvalidQueryError: 生成结果未通过校验。
            LLMUnavailableError: 模型不可用。
        """
        started = time.perf_counter()
        result, _ = self._generate_and_execute(question, None, self._schema(None))
        timings = {"graph": _ms(started)}
        names = _names(result)
        if not names:
            return RecallResult(
                timings=timings,
                status=AnswerStatus.INSUFFICIENT,
                path="nl2cypher",
                empty=True,
            )
        if verify_anchor and name:
            verify_started = time.perf_counter()
            anchored = self._anchored_by_name(name, names)
            timings["verify"] = _ms(verify_started)
            if not anchored:
                logger.info("agent nl2cypher result not anchored on %s", name)
                return RecallResult(
                    timings=timings,
                    status=AnswerStatus.INSUFFICIENT,
                    path="nl2cypher",
                    gate=REASON_UNANCHORED,
                )
        return RecallResult(
            text="、".join(names),
            evidence=(
                Evidence(
                    kind=EvidenceKind.GRAPH,
                    title=name or "知识图谱",
                    detail="自动生成的图谱查询",
                ),
            ),
            timings=timings,
            status=AnswerStatus.OK,
            path="nl2cypher",
        )

    # --- 模板路径 ---
    def _template_segment(
        self,
        facts: list[tuple[HopSpec, GraphResult]],
        totals: dict[tuple[str, str], int],
        timings: dict[str, int],
        notes: list[str],
        intent_value: str,
    ) -> RecallResult:
        """把模板查询结果整理成召回结果。

        Args:
            facts: 每跳的意图与结果。
            totals: 被截断的那几跳的真实总数。
            timings: 已累计的耗时。
            notes: 已有说明。
            intent_value: 主意图值。

        Returns:
            召回结果。
        """
        parts: list[str] = []
        misses: list[str] = []
        evidence: list[Evidence] = []
        for hop, result in facts:
            formatted = format_answer(
                hop.intent, hop.entity, result, total=totals.get(hop.key)
            )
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
        return RecallResult(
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
    ) -> RecallResult:
        """生成并执行 NL2Cypher，失败时按上限重试。

        Args:
            ctx: 执行上下文。
            question: 已链接实体的问题。
            timings: 已累计的耗时。
            notes: 已有说明。
            intent_value: 主意图值。
            decision: 资格判定；影子模式下即使被拦也继续执行，只记录结论。

        Returns:
            召回结果。
        """
        entity_names = [entity.name for entity in question.entities]
        name = entity_names[0] if entity_names else None
        schema = self._schema(notes)
        started = time.perf_counter()
        last_error: str | None = None

        for _attempt in range(1 + self._max_retry):
            try:
                result, query = self._generate_and_execute(ctx.text, last_error, schema)
            except GraphUnavailableError as exc:
                logger.warning("nl2cypher execution failed: %s", exc.detail)
                return self._failed(timings, "知识图谱查询失败")
            except (InvalidQueryError, LLMUnavailableError) as exc:
                last_error = exc.detail or exc.user_message
                logger.info("nl2cypher attempt rejected: %s", last_error)
                continue

            timings["graph"] = _ms(started)
            # 判定结论只用于解释：它回答「这题本来在图谱范围内吗」，不决定结果去留
            gate_value = self._gate_value(decision)
            if result.empty:
                hint = self._empty_hint(query.cypher)
                return RecallResult(
                    text=hint or INSUFFICIENT_TEXT,
                    timings=timings,
                    notes=tuple(notes) + ((EMPTY_HINT_NOTE,) if hint else ()),
                    status=AnswerStatus.INSUFFICIENT,
                    intent=intent_value,
                    path="nl2cypher",
                    gate=gate_value,
                    empty=True,
                    cypher=_clip(query.cypher),
                )
            names = _names(result)
            if self._gate_mode >= 1 and names:
                verify_started = time.perf_counter()
                anchored = self._anchored(decision.anchors, names)
                # 链接器没认出实体时，再让生成语句自证一次（口语化问法的常见情形）
                if not anchored and not decision.anchors:
                    self_anchor = self._self_anchor(query, names)
                    if self_anchor:
                        anchored = True
                        if name is None:
                            name = self_anchor
                # 0 毫秒也是有意义的观测值：阶段耗时里保留这一项
                timings["verify"] = _ms(verify_started)
                if not anchored:
                    # 探针是「标记可疑」，不是「一票否决」：链接器本身会错（把
                    # 「糖尿病和高血压」并成一个病名），一票否决等于把它的错误
                    # 再放大一次。硬拦截留给 EXPLAIN 与 V7/V8。
                    logger.info("generated result is not anchored: %s", name)
                    notes.append(UNANCHORED_NOTE)
                    gate_value = REASON_UNANCHORED
            notes.append("该问题由自动生成的图谱查询回答")
            # 取数顶到上限时另跑一次抬高 LIMIT 的同一语句，拿到精确总数：
            # 生成的查询是模型写的，没法像模板那样改成 count(...)，只能重跑。
            # 上限以语句里实际写的那一个为准（模型常自己写 LIMIT 20）。
            capped = effective_limit(query.cypher) or self._limit
            total = self._probe_total(query) if len(names) >= capped else None
            total_count = total if total is not None and total > len(names) else len(names)
            # 展示上限按意图类型取：关系型 30、属性型 12（长列表塞进正文会淹掉结论）
            try:
                limit_for_intent = display_limit(SPECS[Intent(intent_value)])
            except (ValueError, KeyError):
                limit_for_intent = MAX_ITEMS
            shown = list(names[:limit_for_intent])
            text = self._phrased_text(
                intent_value,
                name,
                shown,
                query.cypher,
                count=None if total_count > len(shown) else len(shown),
            )
            if total_count > len(shown):
                text = (
                    f"{text.rstrip('。')}"
                    f"（图谱里共 {total_count} 种，这里列出前 {len(shown)} 种）。"
                )
            detail = "自动生成的图谱查询"
            if total_count > len(shown):
                detail = f"自动生成的图谱查询（共 {total_count} 种）"
            return RecallResult(
                text=text,
                evidence=(
                    Evidence(
                        kind=EvidenceKind.GRAPH,
                        title=name or "知识图谱",
                        detail=detail,
                    ),
                ),
                timings=timings,
                notes=tuple(notes),
                status=AnswerStatus.OK,
                intent=intent_value,
                path="nl2cypher",
                gate=gate_value,
                cypher=_clip(query.cypher),
            )

        timings["graph"] = _ms(started)
        return RecallResult(
            text=NL2CYPHER_FAILED_TEXT,
            timings=timings,
            notes=tuple(notes),
            status=AnswerStatus.INSUFFICIENT,
            intent=intent_value,
            path="nl2cypher",
            gate=self._gate_value(decision),
        )

    def _generate_and_execute(
        self,
        question: str,
        hint: str | None,
        schema: GraphSchema,
    ) -> tuple[GraphResult, GraphQuery]:
        """生成 → 结构校验 → 预演 → 执行（唯一的生成式查询实现）。

        Args:
            question: 用户问题。
            hint: 上次失败的报错原文，用于修正重试。
            schema: 结构白名单。

        Returns:
            (查询结果, 实际执行的查询)，后者供前端折叠回显与截断探测复用。

        Raises:
            LLMUnavailableError: 未注入生成器或模型不可用。
            InvalidQueryError: 生成结果未通过校验。
            GraphUnavailableError: 图谱不可用。
        """
        if self._planner is None:
            raise LLMUnavailableError("未注入 NL2Cypher 生成器")
        query = self._planner.generate(question, hint=hint)
        verify_schema(query.cypher, schema)
        if self._inspector is not None:
            self._inspector.explain(query)
        return self._graph.execute(query), query

    def _anchored(self, anchors: Sequence[Entity], names: Sequence[str]) -> bool:
        """校验结果有没有挂在锚点上（R3）。

        任一锚点通过即算通过：结果只取前 30 条，是抽样不是全量，要求「每个锚点都
        出现在这 30 条里」会把正确查询判成未锚定（交集题尤其明显）。

        Args:
            anchors: 锚点实体；为空说明没有可校验的基准。
            names: 生成查询返回的名称列表。

        Returns:
            True 表示至少一个锚点连上了结果；查询失败按未锚定处理。
        """
        if not anchors or not names:
            return False
        for anchor in anchors:
            try:
                result = self._graph.execute(build_anchor_probe(anchor, names))
            except (GraphUnavailableError, DomainError):
                logger.warning("anchor probe failed: %s", anchor.name)
                continue
            hit = result.rows[0].get("hit") if result.rows else 0
            if hit:
                return True
        return False

    def _anchored_by_name(self, name: str, names: Sequence[str]) -> bool:
        """只知道实体名、不知道标签时的锚定校验（agent 的生成工具用）。

        Args:
            name: 实体标准名。
            names: 生成查询返回的名称列表。

        Returns:
            True 表示至少有一个结果沿一跳连回该实体；查询失败按未锚定处理。
        """
        if not name or not names:
            return False
        try:
            result = self._graph.execute(build_name_probe(name, names))
        except (GraphUnavailableError, DomainError):
            logger.warning("name anchor probe failed: %s", name)
            return False
        return bool(result.rows[0].get("hit")) if result.rows else False

    def _self_anchor(self, query: GraphQuery, names: Sequence[str]) -> str | None:
        """无锚点时，用生成语句里自己写的实体名做一次自锚定。

        口语化问题常常链不到实体：「头有点晕」里的「头晕」不连续，链接器只做精确/
        别名匹配，于是 0 实体、`no_anchor`，但生成式照样写出了 `{name: '头晕'}`。
        这里把语句里的实体名反过来查图谱：它确实存在、且结果沿一跳连得回去，
        就说明模型自己给出了锚点——不必因为链接器没认出而来一句「仅供参考」。

        只认语句里出现的中文名，最多试 5 个；查不到就是没有，不猜。

        Args:
            query: 实际执行的生成式查询。
            names: 查询结果里的名称列表。

        Returns:
            自锚定成功的实体名；没有则 None。
        """
        for candidate in [*_param_entities(query.params), *_cypher_literals(query.cypher)][:5]:
            if self._anchored_by_name(candidate, names):
                logger.info("generated result self-anchored on %s", candidate)
                return candidate
        return None

    def _schema(self, notes: list[str] | None) -> GraphSchema:
        """读取结构白名单，并与静态声明比对漂移。

        Args:
            notes: 用于追加降级说明的列表，None 表示不需要说明。

        Returns:
            结构快照；无自省端口或读取失败时为空 GraphSchema（验证会跳过白名单）。
        """
        if self._inspector is None:
            return GraphSchema()
        try:
            actual = self._inspector.schema()
        except GraphUnavailableError:
            if notes is not None:
                notes.append("图谱结构信息不可用，已跳过结构校验")
            return GraphSchema()
        # 声明是提示词与白名单的真相，运行时只用来发现「库变了」。
        # 用替换语义：同类漂移消失后再出现会重新报警，不会被一次记录永久吞掉。
        for missing in self._drift.fresh(MEDICAL_GRAPH_SCHEMA.drift(actual)):
            logger.warning("graph schema drift: missing %s", missing)
        return actual

    def _failed(self, timings: dict[str, int], note: str) -> RecallResult:
        """构造一段"图谱不可用"的结果。

        Args:
            timings: 已累计耗时。
            note: 说明。

        Returns:
            `failed=True` 的召回结果。
        """
        return RecallResult(
            text=FAILED_TEXT,
            timings=dict(timings),
            notes=(note,),
            status=AnswerStatus.ERROR,
            failed=True,
        )


def _clip(cypher: str, limit: int = CYPHER_ECHO_LIMIT) -> str:
    """截断生成式查询，避免把超长语句塞进响应与会话记录。

    Args:
        cypher: 实际执行的 Cypher。
        limit: 最大字符数。

    Returns:
        不超过 limit 的语句；被截断时以省略号结尾。
    """
    text = " ".join(cypher.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


_LITERAL_TERM = re.compile(r"\{\s*name\s*:\s*['\"]([^'\"]+)['\"]")
_LITERAL_EQ = re.compile(r"\.name\s*=\s*['\"]([^'\"]+)['\"]")
_LITERAL_IN = re.compile(r"\.name\s+IN\s*\[([^\]]*)\]", re.IGNORECASE)
_QUOTED = re.compile(r"['\"]([^'\"]+)['\"]")


def _alias_notes(entities: Sequence[Entity]) -> list[str]:
    """把「用户说的词 → 图谱里的名字」写成说明。

    Args:
        entities: 已链接的实体。

    Returns:
        说明列表；没有别名命中时为空。
    """
    notes: list[str] = []
    for entity in entities:
        if entity.match == "alias" and entity.matched_text and entity.matched_text != entity.name:
            notes.append(f"「{entity.matched_text}」在图谱里叫「{entity.name}」")
    return notes


def _literal_terms(cypher: str) -> list[str]:
    """从生成的语句里取出写死的实体名，按首次出现排序去重。

    用途只有一个：让交集题的结论句子能说出「同时满足哪几个条件」。生成器现在
    直接写字面量，所以这里读的是语句本身，不依赖链接器——链接器在连词句上本来
    就给不全。

    Args:
        cypher: 实际执行的生成式查询。

    Returns:
        实体名字面量列表；没有字面量时为空。
    """
    found: list[str] = []
    for pattern in (_LITERAL_TERM, _LITERAL_EQ):
        for value in pattern.findall(cypher):
            if value not in found:
                found.append(value)
    for group in _LITERAL_IN.findall(cypher):
        for value in _QUOTED.findall(group):
            if value not in found:
                found.append(value)
    return found


def _param_entities(params: Mapping[str, Any] | None) -> list[str]:
    """从生成语句的参数里挑出「像实体名」的字符串。

    生成式查询的实体名都在参数里（`{name: '头晕'}`、`{names: ['头晕','眩晕']}`），
    这里只做格式过滤：2–20 字、含中文、去重。名字到底存不存在由图谱探针回答，
    这里不猜。

    Args:
        params: 生成查询的参数。

    Returns:
        候选实体名，按出现顺序。
    """
    found: list[str] = []
    for value in (params or {}).values():
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if not isinstance(item, str):
                continue
            name = item.strip()
            if not 2 <= len(name) <= 20:
                continue
            if not any("\u4e00" <= char <= "\u9fff" for char in name):
                continue
            if name not in found:
                found.append(name)
    return found


def _cypher_literals(cypher: str) -> list[str]:
    """从生成语句的**字面量**里挑出实体名。

    没有链接到实体时，规划器拿不到 `$name`，常把名字直接写进语句
    （`{name:'头晕'}` 或 `name = "头晕"`）。这里把这两种写法里的名字取出来，
    交给图谱探针判断真假。

    Args:
        cypher: 实际执行的生成式查询。

    Returns:
        候选实体名，按出现顺序去重。
    """
    found: list[str] = []
    patterns = (
        re.compile(r"\{\s*name\s*:\s*['\"]([^'\"]{2,20})['\"]\s*\}"),
        re.compile(r"name\s*=\s*['\"]([^'\"]{2,20})['\"]"),
    )
    for pattern in patterns:
        for match in pattern.finditer(cypher or ""):
            name = match.group(1).strip()
            if any("\u4e00" <= char <= "\u9fff" for char in name) and name not in found:
                found.append(name)
    return found


def _names(result: GraphResult) -> list[str]:
    """抽取结果里的名称列（`name` 优先，兼容 `title`），并去重。

    去重是必须的：模板查询自己带 `RETURN DISTINCT`，但**生成式查询是模型写的**，
    它经常不带 DISTINCT，于是同一个药名会连着出现好几次（2026-12-04 实测：
    「穿心莲片」重复 5 次，30 条里有效信息不到 10 条）。保持首次出现的顺序。

    Args:
        result: 图谱查询结果。

    Returns:
        去重后的名称列表，跳过空值。
    """
    seen: set[str] = set()
    names: list[str] = []
    for row in result.rows:
        value = row.get("name") or row.get("title")
        if not value:
            continue
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        names.append(text)
    return names


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: perf_counter 起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)
