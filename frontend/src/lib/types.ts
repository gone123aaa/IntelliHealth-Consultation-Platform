/**
 * 后端响应的类型定义。
 *
 * 与 `contexts/medical_qa/interfaces/schema.py` 一一对应；后端加字段时同步这里。
 * 注意：`status` 是业务状态，HTTP 200 也可能 `error`，不要用 HTTP 码判断成败。
 */

export type ChatStatus = 'ok' | 'degraded' | 'insufficient' | 'error'

export type ChatMode = 'auto' | 'rag' | 'graph' | 'hybrid' | 'agent'

export type RouteKind = 'graph' | 'rag' | 'hybrid' | 'agent' | 'direct' | 'fallback'

export type EvidenceKind = 'graph' | 'document' | 'model'

export type EvidenceStage = 'graph' | 'rag' | null

export interface EvidenceItem {
  kind: EvidenceKind
  title: string
  detail: string | null
  source: string | null
  stage: EvidenceStage
}

export interface AgentTraceItem {
  tool: string
  args: Record<string, unknown>
  ms: number
  ok: boolean
  note: string | null
}

export interface ChatMeta {
  intent: string | null
  route: RouteKind | null
  mode: ChatMode | null
  timings: Record<string, number>
  notes: string[]
  agent_trace: AgentTraceItem[]
  cached: boolean
  elapsed_ms: number
  degraded: boolean
  /** 图谱走的路：template / nl2cypher / none；非图谱路线为 null。 */
  graph_path?: string | null
  /** 资格判定结论（被门槛拦下或结果被锚定校验丢弃时非空）。 */
  gate?: string | null
  /** 实际执行的生成式查询（最多 500 字），仅生成式回答有值。 */
  cypher?: string | null
  /** 是否被事实护栏拦截（正文已换成说明，原答案不予展示）。 */
  blocked?: boolean
}

export interface ChatResponse {
  answer: string
  status: ChatStatus
  intent: string | null
  evidence: EvidenceItem[]
  disclaimer: string | null
  meta: ChatMeta
  /** 本次问答所属会话；不带 conversation_id 调用时由服务端新建。 */
  conversation_id?: string | null
  /** 写入会话的那条回答消息 id。 */
  message_id?: number | null
  /** 有上文时改写后的问题（代词与省略已被消解）。 */
  resolved_question?: string | null
}

/** 会话里的一条消息（一问一答各一条）。 */
export interface ConversationMessage {
  id: number
  mode: string
  role: 'user' | 'assistant'
  text: string
  status: ChatStatus | null
  resolved_question: string | null
  evidence: EvidenceItem[]
  notes: string[]
  agent_trace: AgentTraceItem[]
  elapsed_ms: number
  created_at: string
  /** 图谱走的路（template / nl2cypher / none）；随消息落库，刷新后仍可回显。 */
  graph_path?: string | null
  gate?: string | null
  cypher?: string | null
}

/** 会话摘要（列表用）。 */
export interface ConversationItem {
  id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
  /** 会话的检索方式，由首问锁定；老会话由服务端按首条消息现算。空会话为 null。 */
  mode?: string | null
}

export interface ConversationDetail extends ConversationItem {
  messages: ConversationMessage[]
}

export interface ConversationListResponse {
  items: ConversationItem[]
}

export interface ErrorBody {
  code: string
  message: string
}

export interface ErrorResponse {
  error: ErrorBody
}

export type Role = 'user' | 'admin'

export interface Session {
  username: string
  role: Role
  role_label: string
}

export interface ConfigItem {
  key: string
  value: string
  source: 'env' | 'override'
  editable: boolean
}

export interface ConfigResponse {
  items: ConfigItem[]
}

export interface ErrorEvent {
  id: number
  ts: string
  level: string
  code: string
  message: string
  path: string | null
  elapsed_ms: number
  /** 请求标识：与问答记录、访问日志里的是同一个，便于串起一次请求的来龙去脉。 */
  request_id: string | null
  /** 异常类名或阶段说明；比错误码更能定位问题。 */
  detail: string | null
  mode: string | null
}

export interface ErrorListResponse {
  items: ErrorEvent[]
}

/** 一条问答记录：问题与回答都原文保留，用来发现「答不了」的问题。 */
export interface QaRecord {
  id: number
  ts: string
  username: string
  role: string
  mode: string | null
  route: string | null
  status: ChatStatus
  intent: string | null
  elapsed_ms: number
  evidence_count: number
  degraded: boolean
  cached: boolean
  question: string
  answer: string
  /** 管理员标过「已看过」之后不再出现在待改进列表里。 */
  handled: boolean
  /** 图谱走的路：template / nl2cypher / none；非图谱路线为 null。 */
  graph_path: string | null
  /** 资格判定结论；被门槛拦下或结果被锚定校验丢弃时非空。 */
  gate: string | null
}

/** 本页记录的图谱路径分布（筛选栏上的计数）。 */
export interface QaRecordSummary {
  total: number
  template: number
  nl2cypher: number
  none: number
  /** 被资格门槛真正拦下的条数（不含影子期只记录的 shadow:）。 */
  gate_blocked: number
  rag: number
  graph: number
  hybrid: number
  agent: number
  /** 旧调用方/探针走的 auto：不在界面上，但记录里会出现。 */
  auto: number
}

/** 上次构建的语料快照（概览页用）。 */
export interface CorpusResponse {
  files: number
  pages: number
  chunks: number
  elapsed_s: number
  built_at: string | null
  collection: string
  /** manifest 是否可读；false 时上面的数字都不可信。 */
  available: boolean
}

/** 上传目录里的一个 PDF。 */
export interface DocumentItem {
  name: string
  size: number
  modified_at: string
  sha256: string
}

export interface DocumentListResponse {
  items: DocumentItem[]
  directory: string
}

export interface DocumentUploadResponse {
  duplicate: boolean
  name: string
  items: DocumentItem[]
}

export interface QaRecordListResponse {
  items: QaRecord[]
  summary: QaRecordSummary
  /** 符合当前筛选条件的总条数。 */
  total: number
  page: number
  page_size: number
}

export interface ComponentHealth {
  ok: boolean
  detail: string | null
  elapsed_ms: number
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  ready: boolean
  version: string
  components: Record<string, ComponentHealth>
}

export interface ReindexProgress {
  done: number
  total: number
  phase: string
}

export interface ReindexLastBuild {
  created_at: string | null
  files: number
  chunks: number
  elapsed_s: number
  collection: string | null
}

export interface ReindexStatus {
  status?: string
  running: boolean
  ok: boolean | null
  started_at: number | null
  finished_at: number | null
  error: string | null
  error_detail: string | null
  progress: ReindexProgress
  /** 上一次成功构建的产物信息，读自 ingest manifest；从未构建过为 null。 */
  last_build: ReindexLastBuild | null
}

/** 模式的中文展示名；auto 不出现在界面上。 */
export const MODE_LABELS: Record<Exclude<ChatMode, 'auto'>, string> = {
  rag: '文献',
  graph: '图谱',
  hybrid: '双路',
  agent: '工具',
}

/** 实际路径的中文展示名；六个值必须齐全，缺一个就会掉进"未知路径"。 */
export const ROUTE_LABELS: Record<RouteKind, string> = {
  graph: '图谱',
  rag: '文献',
  hybrid: '双路',
  agent: '工具',
  direct: '直接回答',
  fallback: '兜底路径',
}

/** 阶段耗时条的顺序固定，与契约 2.6 一致。 */
export const TIMING_ORDER = [
  'link',
  'graph',
  'retrieve',
  'generate',
  'guard',
  'compose',
  'agent',
] as const
