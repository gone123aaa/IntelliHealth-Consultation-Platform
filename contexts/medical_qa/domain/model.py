"""领域模型：与框架无关的值对象。

职责：
- 定义问答链路流转的全部数据结构（问题、实体、回答、证据、文档块、图谱查询与结果）。
- 提供文本归一化等纯函数，供实体匹配、缓存 key、去重使用。

主要定义：
- 枚举：EntityLabel / AnswerStatus / EvidenceKind / Route
- 函数：normalize_text
- 值对象：Entity / Question / Evidence / Answer / DocumentChunk / DocumentHit / GraphQuery / GraphResult

约束：本模块只依赖标准库，禁止 import fastapi / neo4j / pymilvus / openai。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Literal, Mapping, Sequence


class EntityLabel(str, Enum):
    """知识图谱节点标签。

    取值与 Neo4j 中的 label 完全一致，Cypher 模板直接使用其 value 拼接标签名。

    Attributes:
        DISEASE: 疾病节点。
        SYMPTOM: 症状节点。
        DRUG: 药品节点。
        FOOD: 食品节点。
        CHECK: 检查项目节点。
        DEPARTMENT: 科室节点。
        PRODUCER: 药品生产厂商节点。
    """

    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    FOOD = "Food"
    CHECK = "Check"
    DEPARTMENT = "Department"
    PRODUCER = "Producer"


class AnswerStatus(str, Enum):
    """回答的对外状态，直接映射到 /v1/chat 响应体的 status 字段。

    Attributes:
        OK: 正常回答。
        DEGRADED: 某个依赖降级，但仍给出了可用回答。
        INSUFFICIENT: 依据不足，已明确提示用户。
        ERROR: 无法回答（如非法请求）。
    """

    OK = "ok"
    DEGRADED = "degraded"          # 依赖降级但仍有可用回答
    INSUFFICIENT = "insufficient"  # 依据不足，已明确提示
    ERROR = "error"                # 无法回答


class EvidenceKind(str, Enum):
    """回答证据来源类型。

    Attributes:
        GRAPH: 来自 Neo4j 知识图谱。
        DOCUMENT: 来自文献检索（Milvus/BM25 召回）。
        MODEL: 预留给模型自身生成的内容（当前无产出）。
    """

    GRAPH = "graph"
    DOCUMENT = "document"
    MODEL = "model"


class Route(str, Enum):
    """本次问答实际走的路由，写入响应体 meta.route。

    Attributes:
        GRAPH: 图谱模板查询。
        RAG: 文献检索增强。
        HYBRID: 图谱 + 文献混合。
        AGENT: LangGraph 多跳 Agent。
        DIRECT: 直接回答（寒暄、开放式但无检索）。
        FALLBACK: 兜底路径（当前仅 Agent 内部异常时使用）。
    """

    GRAPH = "graph"
    RAG = "rag"
    HYBRID = "hybrid"
    AGENT = "agent"
    DIRECT = "direct"
    FALLBACK = "fallback"


_WS = re.compile(r"\s+")
_PUNCT_TAIL = "?？!！。.,，;；:："


def normalize_text(text: str) -> str:
    """归一化用户输入，作为实体匹配与缓存 key 的统一形式。

    处理内容：全角转半角（NFKC）、连续空白压成一个空格、去除首尾空白与句尾标点。

    Args:
        text: 原始用户输入，允许为空串。

    Returns:
        归一化后的字符串；输入为空时返回空串。
    """
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _WS.sub(" ", normalized).strip()
    return normalized.rstrip(_PUNCT_TAIL).strip()


@dataclass(frozen=True, slots=True)
class Entity:
    """问题中识别出的图谱实体（不可变）。

    Attributes:
        name: 图谱中的原始名称，作为 Cypher 参数 $name 使用。
        label: 实体所属节点标签。
        matched_text: 在问句中实际命中的文本（可能是别名或简称）。
        match: 命中方式，exact 精确 / alias 别名 / contains 剂型去尾近似。
        score: 匹配置信度，精确为 1.0，近似为 0.9。
        position: 在归一化问句中的起始下标，用于按出现顺序排序。
    """

    name: str
    label: EntityLabel
    matched_text: str = ""
    match: Literal["exact", "alias", "contains"] = "exact"
    score: float = 1.0
    position: int = 0

    def __post_init__(self) -> None:
        """校验并补全字段：名称为空则报错，标签转枚举，未给命中文本时回填名称。

        Raises:
            ValueError: name 为空或只含空白字符。
        """
        if not self.name or not self.name.strip():
            raise ValueError("entity name must not be empty")
        if not isinstance(self.label, EntityLabel):
            object.__setattr__(self, "label", EntityLabel(self.label))
        if not self.matched_text:
            object.__setattr__(self, "matched_text", self.name)


@dataclass(frozen=True, slots=True)
class Question:
    """一次用户提问及其派生的识别结果（不可变，通过 with_* 派生新对象）。

    Attributes:
        original: 用户原始输入，未做任何加工。
        normalized: 归一化文本，为空时由 __post_init__ 自动计算。
        entities: 实体链接结果，按出现位置排序。
        intent: 意图枚举值（字符串形式）；未分类时为 None。
        confidence: 意图置信度，0~1。
        hints: 额外信号（当前主要留给上层扩展）。
    """

    original: str
    normalized: str = ""
    entities: tuple[Entity, ...] = ()
    intent: str | None = None
    confidence: float = 0.0
    hints: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """校验原始问题非空，并在缺少归一化文本时自动计算。

        Raises:
            ValueError: original 不是字符串或去空白后为空。
        """
        if not isinstance(self.original, str) or not self.original.strip():
            raise ValueError("question must not be empty")
        if not self.normalized:
            object.__setattr__(self, "normalized", normalize_text(self.original))

    def with_entities(self, entities: Sequence[Entity]) -> "Question":
        """派生一个替换了实体列表的新问题对象。

        Args:
            entities: 新的实体序列，内部会转成 tuple 保证不可变。

        Returns:
            新的 Question 实例，其余字段保持原值。
        """
        return replace(self, entities=tuple(entities))

    def with_intent(self, intent: str, confidence: float = 0.0) -> "Question":
        """派生一个写入意图与置信度的新问题对象。

        Args:
            intent: 意图枚举值（字符串）。
            confidence: 置信度，默认 0。

        Returns:
            新的 Question 实例。
        """
        return replace(self, intent=intent, confidence=confidence)

    def entity(self, label: EntityLabel) -> Entity | None:
        """按标签查找第一个匹配实体。

        Args:
            label: 期望的实体标签。

        Returns:
            命中的 Entity；没有则返回 None。
        """
        for item in self.entities:
            if item.label == label:
                return item
        return None

    @property
    def cache_key(self) -> str:
        """返回缓存使用的 key（即归一化文本）。

        Returns:
            归一化后的问句字符串。
        """
        return self.normalized


@dataclass(frozen=True, slots=True)
class Evidence:
    """回答所依据的一条证据，最终序列化进响应体 evidence 数组。

    Attributes:
        kind: 证据来源类型。
        title: 证据标题（疾病名、文献名等）。
        detail: 补充说明（如「疾病-症状（知识图谱）」「[1] 第 3 页」）。
        source: 原始来源标识（文献文件名），图谱证据为 None。
    """

    kind: EvidenceKind
    title: str
    detail: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        """把字符串形式的 kind 统一转换为 EvidenceKind 枚举。"""
        if not isinstance(self.kind, EvidenceKind):
            object.__setattr__(self, "kind", EvidenceKind(self.kind))


@dataclass(frozen=True, slots=True)
class ToolCall:
    """一次工具调用的记录，仅 agent 模式产生。

    Attributes:
        tool: 工具名，取值见四模式契约（graph_template / nl2cypher / doc_search / drug_producer）。
        args: 调用参数，原样保留便于前端展示检索路径。
        ms: 该次调用耗时（毫秒）。
        ok: 是否成功。
        note: 失败原因或补充说明，成功时为 None。
    """

    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)
    ms: int = 0
    ok: bool = True
    note: str | None = None


@dataclass(frozen=True, slots=True)
class Answer:
    """一次问答的最终产物，接口层据此映射 ChatResponse。

    Attributes:
        text: 回答正文。
        status: 回答状态。
        intent: 识别出的意图枚举值。
        route: 实际路由。
        evidence: 证据列表。
        disclaimer: 免责声明。
        degraded: 是否发生依赖降级。
        cached: 是否为缓存命中结果。
        elapsed_ms: 服务端处理耗时（毫秒）。
        mode: 本次执行的模式枚举值（auto / rag / graph / hybrid / agent）。
        timings: 各阶段耗时（毫秒），键序见契约文档；命中缓存时为空。
        notes: 降级、重试等人类可读说明，逐条展示给用户。
        trace: agent 模式的工具调用轨迹，其它模式为空元组。
        resolved_text: 有上文时改写后的问题；与原文相同时为 None。
        graph_path: 图谱回答实际走的路（template / nl2cypher / page / none），非图谱模式为 None。
        gate: 图谱资格判定结论（intent_anchor / multi_anchor / no_graph_intent / no_anchor /
            unanchored；影子期带 shadow: 前缀），未判定为 None。
        cypher: 本次实际执行的生成式查询（截断 500 字），仅供 graph 模式的折叠回显。
        blocked: 是否因事实护栏整段放弃了生成答案（正文只剩图谱事实或一句「已不予展示」）；
            按句删成功时为 False，由 degraded 标记答案不完整。
        disputed: 事实护栏判定的无依据陈述，供界面与评测追溯。
    """

    text: str
    status: AnswerStatus = AnswerStatus.OK
    intent: str | None = None
    route: Route | None = None
    evidence: tuple[Evidence, ...] = ()
    disclaimer: str | None = None
    degraded: bool = False
    cached: bool = False
    elapsed_ms: int = 0
    mode: str | None = None
    timings: Mapping[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    trace: tuple[ToolCall, ...] = ()
    resolved_text: str | None = None
    graph_path: str | None = None
    gate: str | None = None
    cypher: str | None = None
    blocked: bool = False
    disputed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """把字符串形式的 status / route 统一转换为枚举。"""
        if not isinstance(self.status, AnswerStatus):
            object.__setattr__(self, "status", AnswerStatus(self.status))
        if self.route is not None and not isinstance(self.route, Route):
            object.__setattr__(self, "route", Route(self.route))

    def with_cache(self, hit: bool) -> "Answer":
        """派生一个标记了缓存命中的新回答对象。

        Args:
            hit: 是否命中缓存。

        Returns:
            新的 Answer 实例。
        """
        return replace(self, cached=hit)

    @property
    def usable(self) -> bool:
        """判断回答是否可展示给用户（非空且不是 error 状态）。

        Returns:
            True 表示正文非空且状态不是 ERROR。
        """
        return bool(self.text.strip()) and self.status is not AnswerStatus.ERROR


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """文献切分后的一个文本块，是向量库与 BM25 索引的最小单位。

    Attributes:
        chunk_id: 全局唯一 ID，格式为 sha1(来源)[:8]-页码-序号。
        text: 文本块内容。
        source: 来源文件名。
        page: 起始页码（从 1 开始）。
        title: 文档标题。
    """

    chunk_id: str
    text: str
    source: str
    page: int = 0
    title: str = ""

    def __post_init__(self) -> None:
        """校验 ID 与文本非空。

        Raises:
            ValueError: chunk_id 为空，或 text 去空白后为空。
        """
        if not self.chunk_id or not self.text.strip():
            raise ValueError("chunk requires id and text")


@dataclass(frozen=True, slots=True)
class DocumentHit:
    """一次召回命中的文本块及其打分。

    Attributes:
        chunk: 命中的文本块。
        score: 当前检索器给出的分数；融合后为 RRF 分数。
        retriever: 产出该结果的检索器（dense / bm25 / fused）。
        dense_score: 向量检索原始相似度，未参与时为 None。
        bm25_score: BM25 原始分数，未参与时为 None。
    """

    chunk: DocumentChunk
    score: float = 0.0
    retriever: Literal["dense", "bm25", "fused"] = "dense"
    dense_score: float | None = None
    bm25_score: float | None = None


@dataclass(frozen=True, slots=True)
class ToolRequest:
    """模型发起的一次工具调用请求。

    Attributes:
        name: 工具名。
        args: 调用参数，由模型生成，可能缺字段或类型不对，调用方必须校验。
        call_id: 协议侧的调用 id，用于把结果回填给模型。
    """

    name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """一轮工具调用的模型输出。

    Attributes:
        content: 自然语言正文；仅在模型决定结束调用时非空。
        calls: 本轮请求调用的工具；为空表示模型已给出最终回答。
    """

    content: str = ""
    calls: tuple[ToolRequest, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphSchema:
    """图谱的结构白名单：标签、关系与属性名。

    用途：挡住大模型编造的 `:药品`、`-[:导致]->`、`d.主治`。
    `EXPLAIN` 只能验语法——Neo4j 对不存在的标签/关系**不报错，只返回空集**，
    编造出来的查询会静默变成"没有数据"，比报错更危险。

    Attributes:
        labels: 节点标签集合。
        relations: 关系类型集合。
        properties: 属性名集合，可为空（表示不校验属性）。
        edges: (主体标签, 关系, 客体标签) 三元组，可为空（表示不校验方向）。
            `EXPLAIN` 对写反方向的边不报错、只返回空集，必须靠这份声明拦。
        node_properties: 标签 → 该标签允许的属性；可为空（表示不校验属性归属）。
        loaded_at: 加载时刻（monotonic 秒），用于判断缓存是否过期。
    """

    labels: frozenset[str] = frozenset()
    relations: frozenset[str] = frozenset()
    properties: frozenset[str] = frozenset()
    edges: frozenset[tuple[str, str, str]] = frozenset()
    node_properties: Mapping[str, frozenset[str]] = field(default_factory=dict)
    loaded_at: float = 0.0

    def covers(self, labels: Iterable[str] = (), relations: Iterable[str] = ()) -> bool:
        """判断给定标签与关系是否都在白名单内。

        Args:
            labels: 待检查的标签名。
            relations: 待检查的关系类型名。

        Returns:
            True 表示全部命中白名单（大小写敏感，与 Neo4j 一致）。
        """
        return all(name in self.labels for name in labels) and all(
            name in self.relations for name in relations
        )


@dataclass(frozen=True, slots=True)
class GraphQuery:
    """领域层生成的只读查询（Cypher + 参数），由基础设施执行。

    Attributes:
        cypher: 已通过只读校验的 Cypher 语句。
        params: Cypher 参数，至少包含 name，通常包含 limit。
        intent: 产出该查询的意图值，便于日志与排查。
        timeout_s: 单次查询超时时间（秒）。
        max_limit: 单次查询允许的最大行数（用户问答默认 50；内部字典加载可放宽）。
        fallback: 主查询为空时的替代查询（如宜吃 do_eat → recommand_eat）。
    """

    cypher: str
    params: Mapping[str, Any] = field(default_factory=dict)
    intent: str | None = None
    timeout_s: float = 5.0
    # 单次查询允许的最大行数（用户问答默认 50；内部字典加载可放宽）
    max_limit: int = 50
    # 主查询为空时的替代查询（如宜吃 do_eat → recommand_eat）
    fallback: "GraphQuery | None" = None


@dataclass(frozen=True, slots=True)
class GraphResult:
    """图谱查询结果（已归一化为普通字典行）。

    Attributes:
        rows: 结果行，每行是「列名 → 值」的映射。
        columns: 列名顺序。
        summary: 可选的查询摘要，当前未使用。
    """

    rows: tuple[Mapping[str, Any], ...] = ()
    columns: tuple[str, ...] = ()
    summary: str | None = None

    @property
    def empty(self) -> bool:
        """判断结果是否为空。

        Returns:
            True 表示没有任何结果行。
        """
        return not self.rows
