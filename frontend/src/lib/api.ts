/**
 * 后端接口封装。
 *
 * 四条硬规则：
 * 1. 只走同源代理，不直连 127.0.0.1:8000（后端没有 CORS）。
 * 2. 会话在 HttpOnly Cookie 里，fetch 必须带同源凭据。
 * 3. 超时用 AbortController，按模式取不同上限。
 * 4. 401 由调用方决定跳登录，这里只负责如实抛出。
 */

import type {
  ChatMode,
  ChatResponse,
  ConfigResponse,
  ConversationDetail,
  ConversationItem,
  ConversationListResponse,
  CorpusResponse,
  DocumentListResponse,
  DocumentUploadResponse,
  ErrorListResponse,
  ErrorResponse,
  HealthResponse,
  QaRecordListResponse,
  Session,
} from './types'

const BASE = import.meta.env.VITE_API_BASE ?? ''

export const TIMEOUT_MS: Record<ChatMode, number> = {
  graph: 20_000,
  rag: 30_000,
  hybrid: 35_000,
  agent: 45_000,
  auto: 45_000,
}

export class ApiError extends Error {
  readonly code: string
  readonly httpStatus: number

  constructor(message: string, code: string, httpStatus: number) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.httpStatus = httpStatus
  }
}

function isErrorBody(value: unknown): value is ErrorResponse {
  return (
    typeof value === 'object' &&
    value !== null &&
    'error' in value &&
    typeof (value as ErrorResponse).error?.message === 'string'
  )
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 20_000): Promise<T> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`${BASE}${path}`, {
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', ...(init.headers ?? {}) },
      ...init,
      signal: controller.signal,
    })
    const payload: unknown = await response.json().catch(() => null)
    if (!response.ok) {
      const message = isErrorBody(payload) ? payload.error.message : '请求无法处理'
      const code = isErrorBody(payload) ? payload.error.code : 'http_error'
      throw new ApiError(message, code, response.status)
    }
    return payload as T
  } catch (error) {
    if (error instanceof ApiError) throw error
    if (controller.signal.aborted) throw new ApiError('请求超时', 'timeout', 0)
    throw new ApiError('无法连接服务', 'network_error', 0)
  } finally {
    window.clearTimeout(timer)
  }
}

export async function ask(
  question: string,
  mode: ChatMode,
  options: { conversationId?: string | null; signal?: AbortSignal } = {},
): Promise<ChatResponse> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), TIMEOUT_MS[mode])
  const external = options.signal
  const onExternalAbort = () => controller.abort()
  external?.addEventListener('abort', onExternalAbort, { once: true })
  try {
    const response = await fetch(`${BASE}/v1/chat`, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        mode,
        conversation_id: options.conversationId ?? null,
      }),
      signal: controller.signal,
    })
    const payload: unknown = await response.json().catch(() => null)
    if (!response.ok) {
      const message = isErrorBody(payload) ? payload.error.message : '请求无法处理'
      const code = isErrorBody(payload) ? payload.error.code : 'http_error'
      throw new ApiError(message, code, response.status)
    }
    return payload as ChatResponse
  } catch (error) {
    if (error instanceof ApiError) throw error
    if (external?.aborted) throw new ApiError('已取消', 'aborted', 0)
    if ((error as Error)?.name === 'AbortError') throw new ApiError('请求超时', 'timeout', 0)
    throw new ApiError('无法连接服务', 'network_error', 0)
  } finally {
    window.clearTimeout(timer)
    external?.removeEventListener('abort', onExternalAbort)
  }
}

// --- 登录与会话 ---

export function login(username: string, password: string): Promise<Session> {
  return request<Session>('/v1/auth/login', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  })
}

export function logout(): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>('/v1/auth/logout', { method: 'POST' })
}

/** 读取当前会话；未登录时返回 null 而不是抛错。 */
export async function me(): Promise<Session | null> {
  try {
    return await request<Session>('/v1/auth/me')
  } catch (error) {
    if (error instanceof ApiError && error.httpStatus === 401) return null
    throw error
  }
}

// --- 会话 ---

export function listConversations(): Promise<ConversationListResponse> {
  return request<ConversationListResponse>('/v1/conversations')
}

export function getConversation(id: string): Promise<ConversationDetail> {
  return request<ConversationDetail>(`/v1/conversations/${id}`)
}

export function createConversation(title = ''): Promise<ConversationItem> {
  return request<ConversationItem>('/v1/conversations', {
    method: 'POST',
    body: JSON.stringify({ title }),
  })
}

export function renameConversation(id: string, title: string): Promise<ConversationItem> {
  return request<ConversationItem>(`/v1/conversations/${id}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  })
}

export function deleteConversation(id: string): Promise<void> {
  return request<void>(`/v1/conversations/${id}`, { method: 'DELETE' })
}

/** 清空当前账号的全部会话与消息；管理员问答记录不受影响。 */
export function clearConversations(): Promise<{ deleted: number }> {
  return request<{ deleted: number }>('/v1/conversations', { method: 'DELETE' })
}

// --- 管理端 ---

export function adminHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/v1/admin/health', {}, 30_000)
}

/**
 * 深度检测：真的连一次向量库、加载一次 BM25、编码一次文本、调一次模型。
 *
 * 比浅检慢得多（要加载模型），所以只在用户点按钮时调用，不跟随页面打开。
 */
export function adminHealthDeep(): Promise<HealthResponse> {
  return request<HealthResponse>('/v1/admin/health/deep', { method: 'POST' }, 90_000)
}

export function adminRecords(
  limit = 10,
  page = 1,
  status?: string,
  mode?: 'rag' | 'graph' | 'hybrid' | 'agent',
): Promise<QaRecordListResponse> {
  const query = new URLSearchParams({ limit: String(limit), page: String(page) })
  if (status) query.set('status', status)
  if (mode) query.set('mode', mode)
  return request<QaRecordListResponse>(`/v1/admin/records?${query.toString()}`)
}

export function setRecordHandled(id: number, handled: boolean): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>(`/v1/admin/records/${id}`, {
    method: 'PATCH',
    body: JSON.stringify({ handled }),
  })
}

export function clearRecords(): Promise<{ deleted: number }> {
  return request<{ deleted: number }>('/v1/admin/records', { method: 'DELETE' })
}

export function adminConfig(): Promise<ConfigResponse> {
  return request<ConfigResponse>('/v1/admin/config')
}

export function patchConfig(key: string, value: string): Promise<ConfigResponse> {
  return request<ConfigResponse>('/v1/admin/config', {
    method: 'PATCH',
    body: JSON.stringify({ key, value }),
  })
}

export function adminErrors(limit = 50, level?: string): Promise<ErrorListResponse> {
  const query = new URLSearchParams({ limit: String(limit) })
  if (level) query.set('level', level)
  return request<ErrorListResponse>(`/v1/admin/errors?${query.toString()}`)
}

/** 上次构建的语料快照；manifest 不可读时 `available=false`。 */
export function adminCorpus(): Promise<CorpusResponse> {
  return request<CorpusResponse>('/v1/admin/corpus')
}

/** 上传目录里的 PDF 列表。 */
export function adminDocuments(): Promise<DocumentListResponse> {
  return request<DocumentListResponse>('/v1/admin/documents')
}

/**
 * 上传一个 PDF：原始字节 + `X-Filename`，不走 multipart。
 *
 * 后端只落盘、不入库；文件名按 URL 编码放在头里，中文名不会乱码。
 */
export function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  return request<DocumentUploadResponse>(
    '/v1/admin/documents',
    {
      method: 'POST',
      headers: {
        'Content-Type': file.type || 'application/pdf',
        'X-Filename': encodeURIComponent(file.name),
      },
      body: file,
    },
    120_000,
  )
}

export function deleteDocument(name: string): Promise<DocumentListResponse> {
  return request<DocumentListResponse>(`/v1/admin/documents/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  })
}
