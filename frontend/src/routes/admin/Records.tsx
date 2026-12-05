/** 问答记录：按状态与模式筛选、每页 10 条、页脚给本页分布。 */

import { useCallback, useEffect, useState } from 'react'
import { ApiError, adminRecords, clearRecords, setRecordHandled } from '../../lib/api'
import type { QaRecord, QaRecordSummary } from '../../lib/types'
import styles from '../Admin.module.css'
import { GATE_TEXT, PATH_TEXT, STATUS_TEXT, clock, modeText } from './shared'

/** 状态筛选：`待改进` 不再单列——它就是「依据不足 + 报错」的并集，留着反而和下面两枚重复。 */
const STATUS_FILTERS: Array<{ value: '' | 'insufficient' | 'error'; label: string }> = [
  { value: '', label: '全部' },
  { value: 'insufficient', label: '依据不足' },
  { value: 'error', label: '报错' },
]

/** 模式筛选：管理员想看的是「哪个回答模式在答不上来」，不是内部走了模板还是生成式。 */
const MODE_FILTERS: Array<{ value: '' | 'rag' | 'graph' | 'hybrid' | 'agent'; label: string }> = [
  { value: '', label: '全部' },
  { value: 'rag', label: '文献' },
  { value: 'graph', label: '图谱' },
  { value: 'hybrid', label: '双路' },
  { value: 'agent', label: '工具' },
]

/** 每页条数：一屏能扫完，又不用频繁翻页。 */
const PAGE_SIZE = 10

export default function Records() {
  const [records, setRecords] = useState<QaRecord[]>([])
  const [summary, setSummary] = useState<QaRecordSummary | null>(null)
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [status, setStatus] = useState<'' | 'insufficient' | 'error'>('')
  const [mode, setMode] = useState<'' | 'rag' | 'graph' | 'hybrid' | 'agent'>('')
  const [notice, setNotice] = useState<string | null>(null)

  const load = useCallback(async (nextStatus: string, nextMode: string, nextPage: number) => {
    try {
      const value = await adminRecords(
        PAGE_SIZE,
        nextPage,
        nextStatus || undefined,
        (nextMode || undefined) as 'rag' | 'graph' | 'hybrid' | 'agent' | undefined,
      )
      setRecords(value.items)
      setSummary(value.summary)
      setTotal(value.total)
      setPage(value.page)
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '问答记录读取失败')
    }
  }, [])

  useEffect(() => {
    void load('', '', 1)
  }, [load])

  const lastPage = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const statusLabel = STATUS_FILTERS.find((item) => item.value === status)?.label ?? '全部'
  const modeLabel = MODE_FILTERS.find((item) => item.value === mode)?.label ?? '全部'

  function clearFilters() {
    setStatus('')
    setMode('')
    void load('', '', 1)
  }

  function gotoPage(next: number) {
    const target = Math.min(Math.max(1, next), lastPage)
    if (target === page) return
    void load(status, mode, target)
  }

  async function toggleHandled(item: QaRecord) {
    setNotice(null)
    try {
      await setRecordHandled(item.id, !item.handled)
      setRecords((prev) => prev.map((row) => (row.id === item.id ? { ...row, handled: !row.handled } : row)))
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '标记失败')
    }
  }

  async function clearAll() {
    if (!window.confirm('清空后无法恢复，会删除所有账号的问答记录。确认删除？')) return
    setNotice(null)
    try {
      const value = await clearRecords()
      // 列表、计数、页码一起清：只清列表会让页脚还挂着「第 1/3 页 · 共 500 条」
      setRecords([])
      setSummary(null)
      setTotal(0)
      setPage(1)
      setNotice(`已清空 ${value.deleted} 条问答记录`)
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '清空失败')
    }
  }

  return (
    <>
      {notice && (
        <p className={styles.notice} role="status">
          {notice}
          <button type="button" className={styles.dismiss} onClick={() => setNotice(null)} aria-label="关闭提示">
            ×
          </button>
        </p>
      )}

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>问答记录</h2>
          <span className={styles.headActions}>
            <button type="button" className={styles.ghost} onClick={() => void load(status, mode, page)}>
              刷新
            </button>
          </span>
        </div>

        <p className={styles.hintBlock}>
          保留问题与回答原文，用来找出「答不了」的问题；只保留最近 500 条，仅管理员可见。
        </p>

        <div className={styles.filterBar}>
          <span className={styles.filterGroup}>
            <span className={styles.filterLabel}>状态</span>
            {STATUS_FILTERS.map((item) => (
              <button
                key={item.value || 'all'}
                type="button"
                className={styles.chip}
                data-active={status === item.value}
                onClick={() => {
                  setStatus(item.value)
                  void load(item.value, mode, 1)
                }}
              >
                {item.label}
              </button>
            ))}
          </span>
          <span className={styles.filterGroup}>
            <span className={styles.filterLabel}>模式</span>
            {MODE_FILTERS.map((item) => (
              <button
                key={item.value || 'all'}
                type="button"
                className={styles.chip}
                data-active={mode === item.value}
                onClick={() => {
                  setMode(item.value)
                  void load(status, item.value, 1)
                }}
              >
                {item.label}
              </button>
            ))}
          </span>
        </div>

        {records.length === 0 ? (
          <div className={styles.emptyState}>
            <p className={styles.muted}>
              当前筛选：状态「{statusLabel}」· 模式「{modeLabel}」，没有符合条件的记录。
            </p>
            {(status !== '' || mode !== '') && (
              <button type="button" className={styles.ghost} onClick={clearFilters}>
                清空筛选
              </button>
            )}
          </div>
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

        {summary && (
          <p className={`${styles.pageSummary} tnum`}>
            本页 {summary.total} 条 · 文献 {summary.rag} · 图谱 {summary.graph} · 双路 {summary.hybrid} · 工具{' '}
            {summary.agent}
            {summary.auto > 0 ? ` · 自动 ${summary.auto}` : ''} · 门槛拦下 {summary.gate_blocked}
          </p>
        )}

        {total > 0 && (
          <div className={styles.pager}>
            <button type="button" className={styles.ghost} disabled={page <= 1} onClick={() => gotoPage(page - 1)}>
              上一页
            </button>
            <span className={`${styles.pagerInfo} tnum`}>
              第 {page} / {lastPage} 页 · 共 {total} 条
            </span>
            <button
              type="button"
              className={styles.ghost}
              disabled={page >= lastPage}
              onClick={() => gotoPage(page + 1)}
            >
              下一页
            </button>
          </div>
        )}

        <div className={styles.dangerZone}>
          <span className={styles.muted}>清空会删除所有账号的记录，且不可恢复。</span>
          <button type="button" className={styles.danger} onClick={() => void clearAll()}>
            清空全部记录
          </button>
        </div>
      </section>
    </>
  )
}
