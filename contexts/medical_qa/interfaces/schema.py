"""接口层请求/响应模型（Pydantic）。

职责：
- 定义 /v1/chat、/health、/ 等接口的入参与出参结构，供 FastAPI 校验与序列化。

主要定义：
- 健康与元信息：ComponentHealth / HealthResponse / ServiceInfo。
- 错误：ErrorBody / ErrorResponse / ErrorEventItem / ErrorListResponse。
- 问答：ChatRequest / EvidenceItem / ChatMeta / ChatResponse。
- 问答记录：QaRecordItem / QaRecordListResponse / QaRecordPatch。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ComponentHealth(BaseModel):
    """单个依赖组件的健康明细。

    Attributes:
        ok: 是否可用。
        detail: 简短说明。
        elapsed_ms: 探针耗时（毫秒）。
    """

    ok: bool
    detail: str | None = None
    elapsed_ms: int = 0


class HealthResponse(BaseModel):
    """健康检查响应。

    Attributes:
        status: ok / degraded。
        ready: 是否达到可服务状态。
        version: 应用版本。
        components: 组件名 → 明细（键可能增减）。
    """

    status: Literal["ok", "degraded"]
    ready: bool
    version: str
    components: dict[str, ComponentHealth]


class ServiceInfo(BaseModel):
    """服务元信息响应。

    Attributes:
        name: 应用名。
        version: 版本。
        environment: 环境标识。
        docs_url: 文档地址。
    """

    name: str
    version: str
    environment: str
    docs_url: str


class LoginRequest(BaseModel):
    """登录请求。

    Attributes:
        username: 登录名。
        password: 明文密码。
    """

    username: str = Field(min_length=1, max_length=64, description="登录名")
    password: str = Field(min_length=1, max_length=128, description="密码")


class SessionResponse(BaseModel):
    """当前会话。

    Attributes:
        username: 登录名。
        role: user / admin。
        role_label: 角色中文名，供界面直接展示。
    """

    username: str
    role: Literal["user", "admin"]
    role_label: str


class ConfigItem(BaseModel):
    """一项运行配置。

    Attributes:
        key: 配置键。
        value: 当前生效值（字符串形式）。
        source: 值的来源：env / override。
        editable: 是否允许在线修改。
    """

    key: str
    value: str
    source: Literal["env", "override"]
    editable: bool


class ConfigResponse(BaseModel):
    """配置快照。

    Attributes:
        items: 配置项列表。
    """

    items: list[ConfigItem]


class ConfigPatch(BaseModel):
    """在线修改配置。

    Attributes:
        key: 配置键，必须在白名单内。
        value: 新值（字符串，服务端按类型转换）。
    """

    key: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=64)


class ErrorEventItem(BaseModel):
    """一条异常事件。

    Attributes:
        id: 自增主键。
        ts: UTC 时间戳。
        level: 级别。
        code: 错误码。
        message: 简短说明（不含用户问题原文）。
        path: 请求路径。
        elapsed_ms: 请求耗时。
        request_id: 请求标识，与响应头 X-Request-Id 一致。
        detail: 异常类名或阶段说明，仅管理员可见。
        mode: 出错请求的执行模式。
    """

    id: int
    ts: str
    level: str
    code: str
    message: str
    path: str | None = None
    elapsed_ms: int = 0
    request_id: str | None = None
    detail: str | None = None
    mode: str | None = None


class ErrorListResponse(BaseModel):
    """异常事件列表。

    Attributes:
        items: 事件列表，按时间倒序。
    """

    items: list[ErrorEventItem]


class ErrorBody(BaseModel):
    """错误响应体。

    Attributes:
        code: 机器可读错误码。
        message: 用户可读提示。
    """

    code: str
    message: str


class ErrorResponse(BaseModel):
    """统一错误信封。

    Attributes:
        error: 错误详情。
    """

    error: ErrorBody


class ChatRequest(BaseModel):
    """问答请求。

    Attributes:
        question: 自然语言健康问题，1~500 字符。
        mode: 执行模式，缺省 auto 表示由服务端按意图自动路由。
        conversation_id: 会话 id；不传则新建一个会话（兼容旧的单轮调用）。
    """

    question: str = Field(min_length=1, max_length=500, description="自然语言健康问题")
    mode: Literal["auto", "rag", "graph", "hybrid", "agent"] = Field(
        default="auto",
        description="执行模式：auto 自动路由 / rag 文献 / graph 图谱 / hybrid 双路 / agent 工具调用",
    )
    conversation_id: str | None = Field(default=None, max_length=16, description="会话 id")


class EvidenceItem(BaseModel):
    """单条回答证据。

    Attributes:
        kind: graph / document / model。
        title: 证据标题。
        detail: 补充说明。
        source: 原始来源（文献文件名）。
        stage: 证据来自哪一路：graph 或 rag；旧版本返回 null。
    """

    kind: Literal["graph", "document", "model"]
    title: str
    detail: str | None = None
    source: str | None = None
    stage: Literal["graph", "rag"] | None = None


class TraceItem(BaseModel):
    """一次工具调用记录（仅 agent 模式）。

    Attributes:
        tool: 工具名。
        args: 调用参数。
        ms: 耗时（毫秒）。
        ok: 是否成功。
        note: 失败原因或补充说明。
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ms: int = 0
    ok: bool = True
    note: str | None = None


class ChatMeta(BaseModel):
    """问答元信息。

    Attributes:
        intent: 识别意图（与顶层 intent 相同）。
        route: 实际路由。
        mode: 本次执行的模式（回显请求值，不一定是实际路径）。
        timings: 各阶段耗时（毫秒），命中缓存时为空。
        notes: 降级、重试等人类可读说明。
        agent_trace: agent 模式的工具调用轨迹。
        cached: 是否命中缓存。
        elapsed_ms: 服务端耗时。
        degraded: 是否发生降级。
        graph_path: 图谱回答走的路（template / nl2cypher / none），非图谱模式为空；
            agent 模式也记录（按工具实际走过的路，生成式优先）。
        gate: 图谱资格判定结论；影子模式下被拦的问题以 shadow: 前缀出现；
            agent 模式下生成结果被锚定校验丢弃时为 result_not_anchored。
        cypher: 实际执行的生成式查询（最多 500 字），仅 graph 模式的生成式回答有值。
        blocked: 是否被事实护栏拦截（正文已换成说明，原答案不予展示）。
    """

    intent: str | None = None
    route: str | None = None
    mode: str | None = None
    timings: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    agent_trace: list[TraceItem] = Field(default_factory=list)
    cached: bool = False
    elapsed_ms: int = 0
    degraded: bool = False
    blocked: bool = False
    graph_path: str | None = None
    gate: str | None = None
    cypher: str | None = None


class ChatResponse(BaseModel):
    """问答响应。

    Attributes:
        answer: 回答正文。
        status: ok / degraded / insufficient / error。
        intent: 识别意图。
        evidence: 证据列表。
        disclaimer: 免责声明。
        meta: 元信息。
        conversation_id: 本次问答所属会话。
        message_id: 写入会话的那条回答消息 id。
        resolved_question: 有上文时改写后的问题（已消解代词与省略）。
    """

    answer: str
    status: Literal["ok", "degraded", "insufficient", "error"]
    intent: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    disclaimer: str | None = None
    meta: ChatMeta = Field(default_factory=ChatMeta)
    conversation_id: str | None = None
    message_id: int | None = None
    resolved_question: str | None = None


class ConversationCreate(BaseModel):
    """新建会话请求。

    Attributes:
        title: 可选标题；不传时由首问生成。
    """

    title: str = Field(default="", max_length=40)


class ConversationRename(BaseModel):
    """重命名会话请求。

    Attributes:
        title: 新标题，1~40 字。
    """

    title: str = Field(min_length=1, max_length=40)


class ConversationClearResult(BaseModel):
    """清空会话的结果。

    Attributes:
        deleted: 被删除的会话条数。
    """

    deleted: int


class ConversationItem(BaseModel):
    """会话摘要（列表用）。

    Attributes:
        id: 会话 id。
        title: 标题。
        created_at: 创建时间。
        updated_at: 最近更新时间。
        message_count: 消息条数（一问一答算两条）。
        mode: 会话的检索方式（由首问锁定）。老会话没有该列，服务端按首条消息现算；
            连消息都没有的空会话为空。
    """

    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    mode: str | None = None


class ConversationListResponse(BaseModel):
    """会话列表。

    Attributes:
        items: 按最近更新倒序的会话。
    """

    items: list[ConversationItem]


class ConversationMessage(BaseModel):
    """会话里的一条消息。

    Attributes:
        id: 消息 id。
        mode: 该轮使用的模式。
        role: user / assistant。
        text: 正文。
        status: 业务状态（仅 assistant）。
        resolved_question: 改写后的问题（有上文时）。
        evidence: 该轮证据（仅 assistant）。
        notes: 说明列表。
        elapsed_ms: 服务端耗时。
        created_at: 写入时间。
        graph_path: 图谱回答走的路（template / nl2cypher / none），非图谱路线为空。
        gate: 资格判定结论（含 agent 的 result_not_anchored）。
        cypher: 实际执行的生成式查询（最多 500 字），仅生成式结果有值。
    """

    id: int
    mode: str
    role: Literal["user", "assistant"]
    text: str
    status: str | None = None
    resolved_question: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    agent_trace: list[TraceItem] = Field(default_factory=list)
    elapsed_ms: int = 0
    created_at: str
    graph_path: str | None = None
    gate: str | None = None
    cypher: str | None = None


class ConversationDetail(ConversationItem):
    """会话详情：摘要 + 全部消息。

    Attributes:
        messages: 按写入顺序的消息列表（含所有模式线程）。
    """

    messages: list[ConversationMessage] = Field(default_factory=list)


class QaRecordItem(BaseModel):
    """一条问答记录。

    Attributes:
        id: 自增主键。
        ts: UTC 时间戳。
        username: 提问账号。
        role: 账号角色。
        mode: 请求的执行模式。
        route: 实际路由。
        status: 回答状态。
        intent: 识别意图。
        elapsed_ms: 服务端耗时（毫秒）。
        evidence_count: 证据条数。
        degraded: 是否发生降级。
        cached: 是否命中缓存。
        question: 用户问题原文（最多 500 字符）。
        answer: 回答正文（最多 2000 字符）。
        handled: 管理员是否已处理（不再出现在待改进列表）。
        graph_path: 图谱回答走的路（template / nl2cypher / none），非图谱模式为空。
        gate: 图谱资格判定结论。
    """

    id: int
    ts: str
    username: str
    role: str
    mode: str | None = None
    route: str | None = None
    status: Literal["ok", "degraded", "insufficient", "error"]
    intent: str | None = None
    elapsed_ms: int = 0
    evidence_count: int = 0
    degraded: bool = False
    cached: bool = False
    question: str
    answer: str
    handled: bool = False
    graph_path: str | None = None
    gate: str | None = None


class QaRecordSummary(BaseModel):
    """本页记录的分布（管理端列表页脚上的计数）。

    Attributes:
        total: 本页记录数。
        template: 走了模板的条数。
        nl2cypher: 走了生成式查询的条数。
        none: 图谱未命中的条数（含被门槛拦下）。
        gate_blocked: 被资格门槛**真正拦下**的条数（不含影子期只记录的 `shadow:`）。
        rag: 本页文献模式的条数。
        graph: 本页图谱模式的条数。
        hybrid: 本页双路模式的条数。
        agent: 本页工具模式的条数。
    """

    total: int = 0
    template: int = 0
    nl2cypher: int = 0
    none: int = 0
    gate_blocked: int = 0
    rag: int = 0
    graph: int = 0
    hybrid: int = 0
    agent: int = 0
    auto: int = 0


class QaRecordListResponse(BaseModel):
    """问答记录列表。

    Attributes:
        items: 记录列表，按时间倒序。
        summary: 本页的图谱路径分布。
        total: 符合当前筛选条件的总条数（分页用）。
        page: 当前页码，从 1 开始。
        page_size: 每页条数。
    """

    items: list[QaRecordItem]
    summary: QaRecordSummary = Field(default_factory=QaRecordSummary)
    total: int = 0
    page: int = 1
    page_size: int = 50


class QaRecordPatch(BaseModel):
    """更新一条问答记录的处理状态。

    Attributes:
        handled: 是否已处理。
    """

    handled: bool


class CorpusResponse(BaseModel):
    """语料快照（管理端概览页用）。

    Attributes:
        files: 上次构建扫描到的文件数。
        pages: 页数。
        chunks: 块数。
        elapsed_s: 上次构建耗时（秒）。
        built_at: 上次构建时间（manifest 里的 created_at）。
        collection: 向量集合名。
        available: manifest 是否可读；为 False 时其余字段均为 0。
    """

    files: int = 0
    pages: int = 0
    chunks: int = 0
    elapsed_s: float = 0.0
    built_at: str | None = None
    collection: str = ""
    available: bool = False


class DocumentItem(BaseModel):
    """一篇已上传的文献文件。

    Attributes:
        name: 文件名（目录内的 basename）。
        size: 字节数。
        modified_at: 最后修改时间（UTC，ISO8601）。
        sha256: 内容哈希，用于去重与核对。
    """

    name: str
    size: int = 0
    modified_at: str = ""
    sha256: str = ""


class DocumentListResponse(BaseModel):
    """上传目录的文件列表。

    Attributes:
        items: 文件列表，按修改时间倒序。
        directory: 上传目录（相对项目根）。
    """

    items: list[DocumentItem] = Field(default_factory=list)
    directory: str = ""


class DocumentUploadResponse(BaseModel):
    """一次上传的结果。

    Attributes:
        duplicate: 内容已存在时为 True，此时不会重复落盘。
        name: 实际落盘的文件名（重复时为已存在的那个文件）。
        items: 上传后的完整列表。
    """

    duplicate: bool = False
    name: str = ""
    items: list[DocumentItem] = Field(default_factory=list)
