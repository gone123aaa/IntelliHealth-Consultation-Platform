/** 管理端各页共用的文案与格式化工具。 */

import { MODE_LABELS, type ChatStatus } from '../../lib/types'

/** 记录里的模式用中文显示；历史数据可能存着已下线的模式名，查不到就原样给。 */
const MODE_LABEL_MAP: Record<string, string> = MODE_LABELS

export function modeText(value: string | null): string {
  if (!value) return '—'
  if (value === 'auto') return '自动'
  return MODE_LABEL_MAP[value] ?? value
}

export const CONFIG_HINTS: Record<string, string> = {
  agent_timeout_s: '工具模式单次问答的时间预算（秒）',
  agent_max_steps: '工具模式最多几轮模型调用',
  agent_max_tool_calls: '工具模式最多几次工具调用',
  hybrid_doc_top_k: '双路模式文献段召回条数',
  retrieval_min_score: '文献相似度阈值（低于它的片段丢弃）',
  graph_topk: '图谱查询返回行数上限',
  graph_recall_gate: '图谱资格门槛：0 关 / 1 影子（只记录）/ 2 开（兜底提示）',
  final_topk: '文献检索最终返回条数',
  auto_strategy: 'auto 路由表版本',
  llm_model: '生成所用模型',
  cache_ttl_s: '回答缓存有效期（秒）',
}

/** 组件名换成中文，运维看的是「哪个依赖坏了」，不是变量名拼写。 */
export const COMPONENT_LABELS: Record<string, string> = {
  neo4j: '图数据库 Neo4j',
  milvus: '向量库 Milvus',
  bm25: '关键词索引 BM25',
  embedding: '向量模型 BGE-M3',
  llm: '生成模型',
}

/** 浅检与深检的字典顺序不同，固定成一张表，避免点一下按钮行就重排。 */
export const COMPONENT_ORDER = ['neo4j', 'milvus', 'bm25', 'embedding', 'llm']

export const STATUS_TEXT: Record<ChatStatus, string> = {
  ok: '有答案',
  degraded: '降级作答',
  insufficient: '依据不足',
  error: '报错',
}

/** 门槛结论换成中文：业务看的是「为什么没答」，不是原因码。 */
export const GATE_TEXT: Record<string, string> = {
  no_graph_intent: '问题没有对应图谱关系',
  no_anchor: '问题里没有图谱实体',
  result_not_anchored: '结果没有挂在实体上',
  intent_anchor: '放到生成式查询',
  multi_anchor: '多个实体一起查',
}

export const PATH_TEXT: Record<string, string> = {
  template: '模板',
  nl2cypher: '自动生成',
  none: '未命中图谱',
  page: '翻页',
}

/**
 * 时间统一按本地时区显示。
 *
 * 后端存的是 UTC（`2026-12-05T02:40:34Z`），直接截掉 T/Z 会显示成 8 小时前，
 * 运维看日志会以为对不上。
 */
export function clock(ts: string): string {
  const date = new Date(ts)
  if (Number.isNaN(date.getTime())) return ts.replace('T', ' ').replace('Z', '')
  const pad = (value: number) => String(value).padStart(2, '0')
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ` +
    `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
  )
}

export function duration(seconds: number): string {
  if (!seconds) return '—'
  const total = Math.round(seconds)
  if (total < 60) return `${total} 秒`
  const minutes = Math.floor(total / 60)
  return `${minutes} 分 ${total % 60} 秒`
}

/** 文件大小：小于 1 MB 给 KB，其余给 MB，一位小数。 */
export function fileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
