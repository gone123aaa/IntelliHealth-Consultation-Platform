import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  ApiError,
  adminConfig,
  adminErrors,
  adminHealth,
  adminHealthDeep,
  adminRecords,
  clearRecords as clearRecordsApi,
  logout as logoutApi,
  patchConfig,
  reindex,
  reindexStatus,
  setRecordHandled,
} from '../lib/api'
import { useSession } from '../lib/session'
import {
  MODE_LABELS,
  type ChatStatus,
  type ConfigItem,
  type ErrorEvent,
  type HealthResponse,
  type QaRecord,
  type QaRecordSummary,
  type ReindexStatus,
} from '../lib/types'
import styles from './Admin.module.css'

/** 记录里的模式用中文显示；历史数据可能存着已下线的模式名，查不到就原样给。 */
const MODE_LABEL_MAP: Record<string, string> = MODE_LABELS

function modeText(value: string | null): string {
  if (!value) return '—'
  return MODE_LABEL_MAP[value] ?? value
}

const CONFIG_HINTS: Record<string, string> = {
  agent_timeout_s: '工具模式单次问答的时间预算（秒）',
  agent_max_steps: '工具模式最多几轮模型调用',
  agent_max_tool_calls: '工具模式最多几次工具调用',
  hybrid_doc_top_k: '双路模式文献段召回条数',
  retrieval_min_score: '文献相似度阈值（低于它的片段丢弃）',
  graph_topk: '图谱查询返回行数上限',
  graph_recall_gate: '图谱资格门槛：0 关 / 1 影子（只记录）/ 2 开（拦截）',
  final_topk: '文献检索最终返回条数',
  auto_strategy: 'auto 路由表版本',
  llm_model: '生成所用模型',
  cache_ttl_s: '回答缓存有效期（秒）',
}

/** 组件名换成中文，运维看的是「哪个依赖坏了」，不是变量名拼写。 */
const COMPONENT_LABELS: Record<string, string> = {
  neo4j: '图数据库 Neo4j',
  milvus: '向量库 Milvus',
  bm25: '关键词索引 BM25',
  embedding: '向量模型 BGE-M3',
  llm: '生成模型',
}

/** 浅检与深检的字典顺序不同，固定成一张表，避免点一下按钮行就重排。 */
const COMPONENT_ORDER = ['neo4j', 'milvus', 'bm25', 'embedding', 'llm']

const STATUS_TEXT: Record<ChatStatus, string> = {
  ok: '有答案',
  degraded: '降级作答',
  insufficient: '依据不足',
  error: '报错',
}

/** 问答记录的筛选：`poor` 是「待改进」的合称，由后端把两种状态并起来。 */
const RECORD_FILTERS: Array<{ value: string; label: string }> = [
  { value: '', label: '全部' },
  { value: 'poor', label: '待改进' },
  { value: 'insufficient', label: '依据不足' },
  { value: 'error', label: '报错' },
]

/** 问答记录每页条数：一屏能扫完，又不用频繁翻页 */
const RECORD_PAGE_SIZE = 20

/** 图谱路径：模板是确定性的，生成是模型写的，未命中说明模板和门槛都没放行。 */
const PATH_FILTERS: Array<{ value: '' | 'template' | 'nl2cypher' | 'none'; label: string }> = [
  { value: '', label: '全部路径' },
  { value: 'template', label: '模板' },
  { value: 'nl2cypher', label: '自动生成' },
  { value: 'none', label: '未命中图谱' },
]

const PATH_TEXT: Record<string, string> = {
  template: '模板',
  nl2cypher: '自动生成',
  none: '未命中图谱',
}

/** 门槛结论换成中文：业务看的是「为什么没答」，不是原因码。 */
const GATE_TEXT: Record<string, string> = {
  no_graph_intent: '问题没有对应图谱关系',
  no_anchor: '问题里没有图谱实体',
  result_not_anchored: '结果没有挂在实体上',
  intent_anchor: '放到生成式查询',
}

function clock(ts: string): string {
  return ts.replace('T', ' ').replace('Z', '')
}

function duration(seconds: number): string {
  if (!seconds) return '—'
  const total = Math.round(seconds)
  if (total < 60) return `${total} 秒`
  const minutes = Math.floor(total / 60)
  return `${minutes} 分 ${total % 60} 秒`
}

export default function Admin() {
  const { session, setSession } = useSession()
  const navigate = useNavigate()

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthDeep, setHealthDeep] = useState(false)
  const [healthAt, setHealthAt] = useState<string | null>(null)
  const [checking, setChecking] = useState(false)
  const [config, setConfig] = useState<ConfigItem[]>([])
  const [errors, setErrors] = useState<ErrorEvent[]>([])
  const [level, setLevel] = useState('')
  const [records, setRecords] = useState<QaRecord[]>([])
  const [recordFilter, setRecordFilter] = useState('poor')
  const [pathFilter, setPathFilter] = useState<'' | 'template' | 'nl2cypher' | 'none'>('')
  const [recordSummary, setRecordSummary] = useState<QaRecordSummary | null>(null)
  const [recordTotal, setRecordTotal] = useState(0)
  const [recordPage, setRecordPage] = useState(1)
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [savingKey, setSavingKey] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [task, setTask] = useState<ReindexStatus | null>(null)
  const pollRef = useRef<number | null>(null)

  const reindexing = Boolean(task?.running)

  const loadHealth = useCallback(async (deep = false) => {
    setChecking(true)
    try {
      const value = deep ? await adminHealthDeep() : await adminHealth()
      setHealth(value)
      setHealthDeep(deep)
      setHealthAt(new Date().toLocaleTimeString('zh-CN', { hour12: false }))
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '运行状态读取失败')
    } finally {
      setChecking(false)
    }
  }, [])

  const loadConfig = useCallback(async () => {
    try {
      const value = await adminConfig()
      setConfig(value.items)
      setDraft(Object.fromEntries(value.items.map((item) => [item.key, item.value])))
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '配置读取失败')
    }
  }, [])

  const loadErrors = useCallback(async (nextLevel: string) => {
    try {
      const value = await adminErrors(50, nextLevel || undefined)
      setErrors(value.items)
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '异常日志读取失败')
    }
  }, [])

  const loadRecords = useCallback(
    async (
      filter: string,
      path: '' | 'template' | 'nl2cypher' | 'none' = '',
      page = 1,
    ) => {
      try {
        const value = await adminRecords(RECORD_PAGE_SIZE, page, filter || undefined, path || undefined)
        setRecords(value.items)
        setRecordSummary(value.summary)
        setRecordTotal(value.total)
        setRecordPage(value.page)
      } catch (error) {
        setNotice(error instanceof ApiError ? error.message : '问答记录读取失败')
      }
    },
    [],
  )

  /** 翻页：只在边界内调用，页码越界会让列表空掉 */
  function gotoPage(next: number) {
    const last = Math.max(1, Math.ceil(recordTotal / RECORD_PAGE_SIZE))
    const target = Math.min(Math.max(1, next), last)
    if (target === recordPage) return
    void loadRecords(recordFilter, pathFilter, target)
    const list = document.getElementById('records')
    if (list) list.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  /** 轮询重建进度：只在 running 为真时挂定时器，结束后按 ok 决定提示内容。 */
  const startPolling = useCallback(() => {
    if (pollRef.current) window.clearInterval(pollRef.current)
    pollRef.current = window.setInterval(async () => {
      try {
        const value = await reindexStatus()
        setTask(value)
        if (!value.running) {
          if (pollRef.current) window.clearInterval(pollRef.current)
          pollRef.current = null
          if (value.ok === false) {
            setNotice(`重建失败：${value.error_detail ?? value.error ?? '未返回原因'}`)
          } else {
            setNotice('语料重建完成，问答缓存已清空')
          }
          void loadHealth()
        }
      } catch (error) {
        if (pollRef.current) window.clearInterval(pollRef.current)
        pollRef.current = null
        setNotice(error instanceof ApiError ? error.message : '重建状态读取失败')
      }
    }, 1500)
  }, [loadHealth])

  useEffect(() => {
    void loadHealth()
    void loadConfig()
    void loadErrors('')
    void loadRecords('poor', '', 1)
    void reindexStatus()
      .then((value) => {
        setTask(value)
        // 打开页面时如果已经在重建，把轮询接上，否则按钮会一直卡在「进行中」
        if (value.running) startPolling()
      })
      .catch(() => undefined)
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current)
    }
  }, [loadConfig, loadErrors, loadHealth, loadRecords, startPolling])

  async function save(key: string) {
    setSavingKey(key)
    setNotice(null)
    try {
      const value = await patchConfig(key, (draft[key] ?? '').trim())
      setConfig(value.items)
      setDraft(Object.fromEntries(value.items.map((item) => [item.key, item.value])))
      setNotice(`已更新 ${key}，下一个请求生效`)
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '保存失败')
    } finally {
      setSavingKey(null)
    }
  }

  async function startReindex() {
    if (reindexing) return
    const last = task?.last_build
    const warning = last
      ? `重建会重新切分并向量化全部文献：上一次用了 ${duration(last.elapsed_s)}（${last.files} 个文件 / ${last.chunks} 块）。期间问答会变慢，确认开始？`
      : '重建会重新切分并向量化全部文献，过程中问答会变慢。确认开始？'
    if (!window.confirm(warning)) return
    setNotice(null)
    try {
      const value = await reindex()
      setTask(value)
      startPolling()
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '启动重建失败')
    }
  }

  async function toggleHandled(item: QaRecord) {
    setNotice(null)
    try {
      await setRecordHandled(item.id, !item.handled)
      setRecords((prev) => prev.map((row) => (row.id === item.id ? { ...row, handled: !row.handled } : row)))
      if (recordFilter === 'poor') void loadRecords('poor', pathFilter, recordPage)
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '标记失败')
    }
  }

  async function clearRecordList() {
    if (!window.confirm('清空后无法恢复。确认删除全部问答记录？')) return
    setNotice(null)
    try {
      const value = await clearRecordsApi()
      setRecords([])
      setNotice(`已清空 ${value.deleted} 条问答记录`)
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '清空失败')
    }
  }

  async function doLogout() {
    try {
      await logoutApi()
    } finally {
      setSession(null)
      navigate('/', { replace: true })
    }
  }

  const components = health
    ? Object.entries(health.components).sort(
        ([a], [b]) => COMPONENT_ORDER.indexOf(a) - COMPONENT_ORDER.indexOf(b),
      )
    : []
  const progress = task?.progress
  const percent = progress && progress.total > 0 ? Math.min(100, Math.round((progress.done / progress.total) * 100)) : 0

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.headerLeft}>
          <p className={styles.title}>管理控制台</p>
          <p className={styles.subtitle}>
            运维视图：只读健康检查、语料重建、运行配置与问答记录。
          </p>
        </div>
        <div className={styles.headerRight}>
          <span className={styles.role}>
            {session?.username} · {session?.role_label}
          </span>
          <button type="button" className={styles.ghost} onClick={doLogout}>
            退出登录
          </button>
        </div>
      </header>

      {notice && (
        <p className={styles.notice} role="status">
          {notice}
          <button type="button" className={styles.dismiss} onClick={() => setNotice(null)} aria-label="关闭提示">
            ×
          </button>
        </p>
      )}

      <div className={styles.grid}>
        {/* --- 运行状态 --- */}
        <section className={styles.card}>
          <div className={styles.cardHead}>
            <h2>运行状态</h2>
            <span className={styles.headActions}>
              <button type="button" className={styles.ghost} onClick={() => void loadHealth(false)} disabled={checking}>
                刷新
              </button>
              <button type="button" className={styles.primary} onClick={() => void loadHealth(true)} disabled={checking}>
                {checking ? '检测中…' : '深度检测'}
              </button>
            </span>
          </div>

          <p className={styles.hintBlock}>
            刷新只确认「产物在不在」，一秒内返回；深度检测会真的连一次向量库、加载一次 BM25 索引、编码一次文本、调一次生成模型，通常要十几秒。
          </p>

          {health ? (
            <>
              <p className={styles.summary} data-state={health.status}>
                {healthDeep
                  ? health.status === 'ok'
                    ? '深度检测通过：依赖都能真的调起来'
                    : '深度检测发现问题，见下表'
                  : health.status === 'ok'
                    ? '浅检通过：产物齐全，未验证可调用'
                    : '有依赖缺失或不可用'}
                {healthAt && <span className={styles.stamp}> · {healthAt}</span>}
              </p>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>组件</th>
                    <th>状态</th>
                    <th>说明</th>
                    <th className={styles.num}>耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {components.map(([name, item]) => (
                    <tr key={name}>
                      <td>{COMPONENT_LABELS[name] ?? name}</td>
                      <td>
                        <span className={styles.dot} data-ok={item.ok} />
                        {item.ok ? '可用' : '不可用'}
                      </td>
                      <td className={styles.muted}>{item.detail ?? '—'}</td>
                      <td className={`${styles.num} tnum`}>{item.elapsed_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className={styles.muted}>读取中…</p>
          )}
        </section>

        {/* --- 语料重建 --- */}
        <section className={styles.card}>
          <div className={styles.cardHead}>
            <h2>语料重建</h2>
            <button type="button" className={styles.primary} onClick={startReindex} disabled={reindexing}>
              {reindexing ? '重建进行中…' : '开始重建'}
            </button>
          </div>

          {task?.last_build ? (
            <dl className={styles.facts}>
              <div>
                <dt>上次构建</dt>
                <dd>{clock(task.last_build.created_at ?? '')}</dd>
              </div>
              <div>
                <dt>规模</dt>
                <dd className="tnum">
                  {task.last_build.files} 个文件 / {task.last_build.chunks} 块
                </dd>
              </div>
              <div>
                <dt>耗时</dt>
                <dd className="tnum">{duration(task.last_build.elapsed_s)}</dd>
              </div>
            </dl>
          ) : (
            <p className={styles.muted}>还没有构建记录。</p>
          )}

          {reindexing && (
            <div className={styles.progressWrap}>
              <div className={styles.progress}>
                <span style={{ width: `${percent}%` }} />
              </div>
              <p className={styles.progressText}>
                {progress && progress.total > 0
                  ? `${progress.done} / ${progress.total} 块 · ${percent}%`
                  : '正在解析文献…'}
                {progress?.phase ? ` · ${progress.phase}` : ''}
              </p>
            </div>
          )}

          {!reindexing && task?.ok === false && (
            <p className={styles.failure} role="alert">
              上一次重建失败：{task.error_detail ?? task.error ?? '未返回原因'}
            </p>
          )}

          <p className={styles.muted}>
            重建会清空向量集合后全量重嵌入，中途失败不会自动回滚，索引可能处于不完整状态。
          </p>
        </section>

        {/* --- 问答记录 --- */}
        <section className={`${styles.card} ${styles.wide}`}>
          <div className={styles.cardHead}>
            <h2>问答记录</h2>
            <span className={styles.filters}>
              {RECORD_FILTERS.map((item) => (
                <button
                  key={item.value || 'all'}
                  type="button"
                  className={styles.chip}
                  data-active={recordFilter === item.value}
                  onClick={() => {
                    setRecordFilter(item.value)
                    void loadRecords(item.value, pathFilter, 1)
                  }}
                >
                  {item.label}
                </button>
              ))}
              <button type="button" className={styles.ghost} onClick={() => void loadRecords(recordFilter, pathFilter, recordPage)}>
                刷新
              </button>
              <button type="button" className={styles.danger} onClick={clearRecordList}>
                清空
              </button>
            </span>
          </div>
          <p className={styles.hintBlock}>
            保留问题和回答原文，用来找出「答不了」的问题；只保留最近 500 条，仅管理员可见。
          </p>

          <div className={styles.pathRow}>
            <span className={styles.pathLabel}>图谱路径</span>
            {PATH_FILTERS.map((item) => (
              <button
                key={item.value || 'all'}
                type="button"
                className={styles.chip}
                data-active={pathFilter === item.value}
                onClick={() => {
                  setPathFilter(item.value)
                  void loadRecords(recordFilter, item.value, 1)
                }}
              >
                {item.label}
              </button>
            ))}
            {recordSummary && (
              <span className={`${styles.pathSummary} tnum`}>
                本页 {recordSummary.total} 条 · 模板 {recordSummary.template} · 生成{' '}
                {recordSummary.nl2cypher} · 未命中 {recordSummary.none} · 门槛拦下{' '}
                {recordSummary.gate_blocked}
              </span>
            )}
          </div>

          {records.length === 0 ? (
            <p className={styles.muted}>
              {recordFilter === 'poor' ? '还没有答不上来的问题。' : '暂无记录。'}
            </p>
          ) : (
            <ol className={styles.records}>
              {records.map((item) => (
                <li key={item.id} className={styles.record} data-status={item.status} data-handled={item.handled}>
                  <details>
                    <summary className={styles.recordSummary}>
                      <span className={styles.recordStatus}>{STATUS_TEXT[item.status]}</span>
                      <span className={styles.recordQ}>{item.question}</span>
                      <span className={styles.recordMeta}>
                        {modeText(item.mode)} · {item.elapsed_ms} ms · {item.evidence_count} 条依据
                        {item.graph_path ? ` · ${PATH_TEXT[item.graph_path] ?? item.graph_path}` : ''}
                      </span>
                    </summary>
                    <div className={styles.recordBody}>
                      <p className={styles.recordLabel}>问</p>
                      <p className={styles.recordQuestion}>{item.question}</p>
                      <p className={styles.recordLabel}>答</p>
                      <p className={styles.recordAnswer}>{item.answer}</p>
                      {item.gate && (
                        <p className={styles.recordGate}>
                          门槛：{GATE_TEXT[item.gate.replace(/^shadow:/, '')] ?? item.gate}
                          {item.gate.startsWith('shadow:') ? '（影子期，仅记录未拦截）' : ''}
                        </p>
                      )}
                      <div className={styles.recordActions}>
                        <span className={styles.muted}>
                          {item.username} · {clock(item.ts)}
                          {item.handled ? ' · 已处理' : ''}
                        </span>
                        <button type="button" className={styles.ghost} onClick={() => void toggleHandled(item)}>
                          {item.handled ? '取消标记' : '标记已处理'}
                        </button>
                      </div>
                    </div>
                  </details>
                </li>
              ))}
            </ol>
          )}

          {recordTotal > 0 && (
            <div className={styles.pager}>
              <button
                type="button"
                className={styles.ghost}
                disabled={recordPage <= 1}
                onClick={() => gotoPage(recordPage - 1)}
              >
                上一页
              </button>
              <span className={`${styles.pagerInfo} tnum`}>
                第 {recordPage} / {Math.max(1, Math.ceil(recordTotal / RECORD_PAGE_SIZE))} 页 · 共 {recordTotal} 条
              </span>
              <button
                type="button"
                className={styles.ghost}
                disabled={recordPage >= Math.max(1, Math.ceil(recordTotal / RECORD_PAGE_SIZE))}
                onClick={() => gotoPage(recordPage + 1)}
              >
                下一页
              </button>
            </div>
          )}
        </section>

        {/* --- 运行配置 --- */}
        <section className={`${styles.card} ${styles.wide}`}>
          <div className={styles.cardHead}>
            <h2>运行配置</h2>
            <span className={styles.muted}>只有标注“可改”的项支持在线修改</span>
          </div>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>配置项</th>
                <th>当前值</th>
                <th>来源</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {config.map((item) => (
                <tr key={item.key}>
                  <td>
                    <code className={styles.code}>{item.key}</code>
                  </td>
                  <td>
                    {item.editable ? (
                      <span className={styles.editRow}>
                        <input
                          className={styles.input}
                          value={draft[item.key] ?? ''}
                          onChange={(event) =>
                            setDraft((prev) => ({ ...prev, [item.key]: event.target.value }))
                          }
                        />
                        <button
                          type="button"
                          className={styles.ghost}
                          onClick={() => void save(item.key)}
                          disabled={savingKey === item.key || (draft[item.key] ?? '') === item.value}
                        >
                          {savingKey === item.key ? '保存中' : '保存'}
                        </button>
                      </span>
                    ) : (
                      <span className="tnum">{item.value}</span>
                    )}
                  </td>
                  <td className={styles.muted}>{item.source === 'override' ? '在线修改' : '配置文件'}</td>
                  <td className={styles.muted}>{CONFIG_HINTS[item.key] ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        {/* --- 异常日志 --- */}
        <section className={`${styles.card} ${styles.wide}`}>
          <div className={styles.cardHead}>
            <h2>异常日志</h2>
            <span className={styles.filters}>
              {['', 'error', 'warning'].map((value) => (
                <button
                  key={value || 'all'}
                  type="button"
                  className={styles.chip}
                  data-active={level === value}
                  onClick={() => {
                    setLevel(value)
                    void loadErrors(value)
                  }}
                >
                  {value === '' ? '全部' : value === 'error' ? '错误' : '警告'}
                </button>
              ))}
              <button type="button" className={styles.ghost} onClick={() => void loadErrors(level)}>
                刷新
              </button>
            </span>
          </div>

          {errors.length === 0 ? (
            <p className={styles.muted}>暂无记录。这里只保存路径、错误码与异常类名，不保存用户问题原文。</p>
          ) : (
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>时间</th>
                  <th>错误码</th>
                  <th>路径</th>
                  <th>请求号</th>
                  <th>说明</th>
                  <th className={styles.num}>耗时</th>
                </tr>
              </thead>
              <tbody>
                {errors.map((item) => (
                  <tr key={item.id}>
                    <td className={`${styles.muted} tnum`}>{clock(item.ts)}</td>
                    <td>
                      <code className={styles.code}>{item.code}</code>
                    </td>
                    <td className={styles.muted}>{item.path ?? '—'}</td>
                    <td className={`${styles.muted} tnum`}>{item.request_id ?? '—'}</td>
                    <td className={styles.detailCell}>
                      {item.message}
                      {item.detail && <span className={styles.detailExtra}>{item.detail}</span>}
                    </td>
                    <td className={`${styles.num} tnum`}>{item.elapsed_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </div>
  )
}
