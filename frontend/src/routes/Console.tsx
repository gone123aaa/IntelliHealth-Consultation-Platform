import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { ApiError, TIMEOUT_MS, ask, logout as logoutApi } from '../lib/api'
import { clearHistory, groupByDay, loadHistory, pushHistory, type HistoryEntry } from '../lib/history'
import { prefersReducedMotion } from '../lib/motion'
import { MODE_GUIDES, PROMPT_GROUPS, type ConsoleMode } from '../lib/prompts'
import { useSession } from '../lib/session'
import {
  MODE_LABELS,
  ROUTE_LABELS,
  TIMING_ORDER,
  type AgentTraceItem,
  type ChatResponse,
  type ChatStatus,
  type EvidenceItem,
} from '../lib/types'
import styles from './Console.module.css'

/** 界面上开放的四种模式。 */
const MODES: ConsoleMode[] = ['rag', 'graph', 'hybrid', 'agent']
const START_MODE: ConsoleMode = 'hybrid'
const MAX_CHARS = 500

function isMode(value: string | null): value is ConsoleMode {
  return value === 'rag' || value === 'graph' || value === 'hybrid' || value === 'agent'
}

/** 每个模式各有一份会话：切换选项卡看的是那一份，不是同一份被覆盖。 */
interface Slot {
  question: string
  answer: ChatResponse | null
  error: string | null
  busy: boolean
  /** 等待超过两秒半才提示「可能要久一点」，避免每次提问都吓人。 */
  slow: boolean
}

function blankSlot(): Slot {
  return { question: '', answer: null, error: null, busy: false, slow: false }
}

function blankSlots(): Record<ConsoleMode, Slot> {
  return { rag: blankSlot(), graph: blankSlot(), hybrid: blankSlot(), agent: blankSlot() }
}

function stageOf(item: EvidenceItem): 'graph' | 'rag' {
  if (item.stage) return item.stage
  return item.kind === 'graph' ? 'graph' : 'rag'
}

/** 文献标题去掉抓取时带上的后缀，避免依据栏被 `_NormalPdf.pdf` 填满。 */
function prettyTitle(title: string): string {
  return title.replace(/_NormalPdf/gi, '').replace(/\.pdf$/i, '').trim()
}

const MODE_ALIAS = MODE_LABELS
/** 历史里可能存着已下线的模式名：查不到就原样显示，不要显示成 undefined。 */
const MODE_LABEL_MAP: Record<string, string> = MODE_LABELS

function modeLabel(value: string | null): string {
  if (!value) return '—'
  return MODE_LABEL_MAP[value] ?? value
}

/**
 * 需要显式提醒的业务状态。
 *
 * `ok` 不加标签——否则每张卡片都挂一个"正常"，噪音大于信息。
 * `degraded` 已有单独标签（由 meta.degraded 驱动，含 status=ok 但走了降级路径的情况）。
 */
const STATUS_LABELS: Partial<Record<ChatStatus, string>> = {
  insufficient: '依据不足',
  error: '无法回答',
}

/** 加载中文案：按模式区分，让用户知道"它在干什么"，而不是只有一个转圈。 */
const LOADING_HINT: Record<ConsoleMode, string> = {
  rag: '正在检索文献',
  graph: '正在查询知识图谱',
  hybrid: '正在查询图谱并检索文献',
  agent: '正在选择工具并逐条查证',
}

const CITE = /^\[(\d+)\]$/

/** 把一段文本里的 [n] 变成可点击的引用按钮。 */
function withCitations(segment: string, prefix: string, onCite: (n: number) => void) {
  return segment.split(/(\[\d+\])/g).map((part, index) => {
    const match = part.match(CITE)
    if (match) {
      const n = Number(match[1])
      return (
        <button
          key={`${prefix}-c${index}`}
          type="button"
          className={styles.cite}
          onClick={() => onCite(n)}
          aria-label={`查看第 ${n} 条依据`}
          aria-controls={`ev-${n}`}
        >
          {n}
        </button>
      )
    }
    return <span key={`${prefix}-t${index}`}>{part}</span>
  })
}

/** 按句切分并逐句入场；引用标记保持可点击。 */
function renderAnswer(text: string, onCite: (n: number) => void) {
  const sentences = text.match(/[^。！？\n]+[。！？]?/g) ?? [text]
  return sentences.map((sentence, index) => (
    <span
      key={`s-${index}`}
      className={styles.sentence}
      style={{ animationDelay: `${Math.min(index * 90, 720)}ms` }}
    >
      {withCitations(sentence, `s${index}`, onCite)}
    </span>
  ))
}

/** 工具调用参数压成一行：只给人看，不追求可解析。 */
function formatArgs(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(' · ')
}

/**
 * 工具调用轨迹：agent 模式唯一的过程可视化。
 *
 * 列表为空时要明确说出来——那说明模型没真的调工具，而是回到了固定编排；
 * 不说的话，用户会以为这次回答也是「一步步查出来的」。
 */
function ToolTrace({ trace }: { trace: AgentTraceItem[] }) {
  if (trace.length === 0) {
    return (
      <p className={styles.traceEmpty}>
        本次没有工具调用记录：回答来自固定编排的回退链路，不是模型自己查的。
      </p>
    )
  }
  return (
    <div className={styles.trace}>
      <p className={styles.traceHead}>工具调用 · {trace.length} 次</p>
      <ol className={styles.traceList}>
        {trace.map((call, index) => (
          <li key={`${call.tool}-${index}`} className={styles.traceItem} data-ok={call.ok}>
            <span className={styles.traceTool}>{call.tool}</span>
            <span className={styles.traceArgs}>{formatArgs(call.args)}</span>
            <span className={`${styles.traceMs} tnum`}>{call.ms} ms</span>
            {!call.ok && call.note && <span className={styles.traceNote}>{call.note}</span>}
          </li>
        ))}
      </ol>
    </div>
  )
}

export default function Console() {
  const [params, setParams] = useSearchParams()
  const modeParam = params.get('mode')
  const mode: ConsoleMode = isMode(modeParam) ? modeParam : START_MODE

  const [slots, setSlots] = useState<Record<ConsoleMode, Slot>>(blankSlots)
  const [input, setInput] = useState('')
  const [history, setHistory] = useState<HistoryEntry[]>(() => loadHistory())
  const [activeCite, setActiveCite] = useState<number | null>(null)
  const [group, setGroup] = useState(PROMPT_GROUPS[0].id)
  const { session, setSession } = useSession()
  const navigate = useNavigate()

  const abortRefs = useRef<Partial<Record<ConsoleMode, AbortController>>>({})
  const nonceRef = useRef<Partial<Record<ConsoleMode, number>>>({})

  const patch = useCallback((target: ConsoleMode, next: Partial<Slot>) => {
    setSlots((prev) => ({ ...prev, [target]: { ...prev[target], ...next } }))
  }, [])

  const send = useCallback(
    async (raw: string, target: ConsoleMode) => {
      const question = raw.trim()
      if (!question) return
      if ([...question].length > MAX_CHARS) {
        patch(target, { error: `问题最多 ${MAX_CHARS} 字，请精简后再发。` })
        return
      }

      abortRefs.current[target]?.abort()
      const controller = new AbortController()
      abortRefs.current[target] = controller
      const nonce = (nonceRef.current[target] ?? 0) + 1
      nonceRef.current[target] = nonce

      // 只有这一路还在等，才轮得到它更新界面：切到别的选项卡不打断它
      const alive = () => nonceRef.current[target] === nonce
      const slowTimer = window.setTimeout(() => {
        if (alive()) patch(target, { slow: true })
      }, 2500)

      setInput('')
      setActiveCite(null)
      patch(target, { question, answer: null, error: null, busy: true, slow: false })

      try {
        const response = await ask(question, target, controller.signal)
        if (!alive()) return
        patch(target, { answer: response, busy: false, slow: false })
        setHistory(pushHistory({ q: question, mode: target, at: Date.now() }))
      } catch (caught) {
        if (!alive()) return
        const apiError = caught instanceof ApiError ? caught : new ApiError('请求失败', 'unknown', 0)
        if (apiError.code === 'aborted') return
        if (apiError.httpStatus === 401) {
          // 会话过期：交给守卫重新登录，不要在这里显示"失败"
          setSession(null)
          navigate(`/login?next=${encodeURIComponent('/chat')}`, { replace: true })
          return
        }
        patch(target, { busy: false, slow: false, error: apiError.message })
      } finally {
        window.clearTimeout(slowTimer)
        if (abortRefs.current[target] === controller) delete abortRefs.current[target]
      }
    },
    [navigate, patch, setSession],
  )

  // 工具模式已下线：老链接带着 ?mode=agent 时把地址改回可用模式，别让地址栏和界面对不上
  useEffect(() => {
    const raw = params.get('mode')
    if (raw && !isMode(raw)) {
      const next = new URLSearchParams(params)
      next.set('mode', START_MODE)
      setParams(next, { replace: true })
    }
  }, [params, setParams])

  // 从 Landing 带过来的问题：自动发送一次，随后清掉 q 参数避免刷新重复提问
  const autoSentRef = useRef(false)
  useEffect(() => {
    const incoming = params.get('q')
    if (!incoming || autoSentRef.current) return
    autoSentRef.current = true
    void send(incoming, mode)
    const next = new URLSearchParams(params)
    next.delete('q')
    setParams(next, { replace: true })
  }, [params, mode, send, setParams])

  const switchMode = (next: ConsoleMode) => {
    if (next === mode) return
    setActiveCite(null)
    const search = new URLSearchParams(params)
    search.set('mode', next)
    setParams(search, { replace: true })
  }

  /** 点正文里的 [n]：高亮右栏对应条目并滚到可见位置。 */
  const focusEvidence = (n: number) => {
    setActiveCite(n)
    const target = document.getElementById(`ev-${n}`)
    target?.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' })
  }

  const active = slots[mode]
  const guide = MODE_GUIDES[mode]
  const activeGroup = PROMPT_GROUPS.find((item) => item.id === group) ?? PROMPT_GROUPS[0]
  const evidence = active.answer?.evidence ?? []
  const graphEvidence = evidence.filter((item) => stageOf(item) === 'graph')
  const docEvidence = evidence.filter((item) => stageOf(item) === 'rag')
  const timingTotal = active.answer
    ? TIMING_ORDER.reduce((sum, key) => sum + (active.answer!.meta.timings[key] ?? 0), 0)
    : 0

  return (
    <div className={styles.page}>
      {/* 左：历史 */}
      <aside className={styles.rail}>
        <div className={styles.railHead}>
          <span>最近提问</span>
          <button
            type="button"
            className={styles.railClear}
            onClick={() => {
              clearHistory()
              setHistory([])
            }}
          >
            清空
          </button>
        </div>
        {groupByDay(history).map((day) => (
          <div key={day.label} className={styles.railGroup}>
            <p className={styles.railLabel}>{day.label}</p>
            {day.items.map((entry) => (
              <button
                key={`${entry.q}-${entry.at}`}
                type="button"
                className={styles.railItem}
                onClick={() => {
                  const target = isMode(entry.mode) ? entry.mode : START_MODE
                  setInput(entry.q)
                  if (target !== mode) {
                    const search = new URLSearchParams(params)
                    search.set('mode', target)
                    setParams(search, { replace: true })
                  }
                  void send(entry.q, target)
                }}
              >
                <span className={styles.railQ}>{entry.q}</span>
                <span className={styles.railMode}>{modeLabel(entry.mode)}</span>
              </button>
            ))}
          </div>
        ))}
        {history.length === 0 && <p className={styles.railEmpty}>还没有提问记录。</p>}
      </aside>

      {/* 中：问答 */}
      <main className={styles.main}>
        <header className={styles.topbar}>
          <div className={styles.topLeft}>
            <Link to="/" className={styles.homeLink}>
              大健康 AI 智能问述平台
            </Link>
            <span className={styles.statusDot} data-state={active.busy ? 'busy' : 'idle'} aria-hidden="true" />
          </div>
          <div className={styles.modeBar} role="group" aria-label="回答模式">
            {MODES.map((item) => (
              <button
                key={item}
                type="button"
                aria-pressed={mode === item}
                className={styles.modeTab}
                data-active={mode === item}
                data-has-answer={Boolean(slots[item].answer)}
                onClick={() => switchMode(item)}
                title={MODE_GUIDES[item].title}
              >
                {MODE_ALIAS[item]}
              </button>
            ))}
          </div>
          <div className={styles.userBox}>
            <span className={styles.userName}>{session?.username}</span>
            <button
              type="button"
              className={styles.userAction}
              onClick={async () => {
                await logoutApi().catch(() => undefined)
                setSession(null)
                navigate('/', { replace: true })
              }}
            >
              退出
            </button>
          </div>
        </header>

        <div className={styles.thread}>
          {/* 空态：讲清楚这个模式在做什么，而不是只留一个输入框 */}
          {!active.answer && !active.busy && !active.error && (
            <section className={styles.guide}>
              <p className={styles.guideKicker}>{MODE_ALIAS[mode]}模式</p>
              <h1 className={styles.guideTitle}>{guide.title}</h1>
              <p className={styles.guideLead}>{guide.lead}</p>
              <dl className={styles.guideMeta}>
                <div>
                  <dt>适合问</dt>
                  <dd>{guide.when}</dd>
                </div>
                <div>
                  <dt>大概多久</dt>
                  <dd>{guide.cost}</dd>
                </div>
              </dl>
            </section>
          )}

          {active.busy && (
            <div className={styles.pending}>
              <p className={styles.pendingQ}>{active.question}</p>
              <p className={styles.pendingHint}>
                {LOADING_HINT[mode]}
                {active.slow ? '——首次会加载本地模型，可能需要二十秒' : ''}
              </p>
              <div className={styles.skeleton} />
              <div className={styles.skeleton} />
            </div>
          )}

          {active.error && !active.busy && (
            <div className={styles.errorBox} role="alert">
              <p>{active.error}</p>
              <button type="button" onClick={() => void send(active.question, mode)}>
                重试
              </button>
            </div>
          )}

          {active.answer && !active.busy && (
            <article className={styles.card} data-status={active.answer.status}>
              {active.question && <p className={styles.askedQ}>{active.question}</p>}
              <div className={styles.cardHead}>
                <span className={styles.tag} data-kind="mode">
                  {modeLabel(active.answer.meta.mode)}
                </span>
                {/* 模式与实际路径一致时只显示一个标签，避免出现「双路 双路」 */}
                {active.answer.meta.route && active.answer.meta.route !== active.answer.meta.mode && (
                  <span className={styles.tag} data-kind="route">
                    {ROUTE_LABELS[active.answer.meta.route]}
                  </span>
                )}
                {active.answer.meta.degraded && (
                  <span className={styles.tag} data-kind="degraded">
                    服务降级
                  </span>
                )}
                {STATUS_LABELS[active.answer.status] && (
                  <span className={styles.tag} data-kind={`status-${active.answer.status}`}>
                    {STATUS_LABELS[active.answer.status]}
                  </span>
                )}
                <span className={`${styles.elapsed} tnum`}>
                  {active.answer.meta.cached ? '缓存命中' : `${active.answer.meta.elapsed_ms} ms`}
                </span>
              </div>

              {active.answer.meta.mode &&
                active.answer.meta.route &&
                active.answer.meta.mode !== 'auto' &&
                active.answer.meta.mode !== active.answer.meta.route && (
                  <p className={styles.mismatch}>
                    选择了「{modeLabel(active.answer.meta.mode)}」，实际走的是「
                    {ROUTE_LABELS[active.answer.meta.route]}」。
                  </p>
                )}

              <p className={styles.answerText}>{renderAnswer(active.answer.answer, focusEvidence)}</p>

              {active.answer.meta.notes.length > 0 && (
                <ul className={styles.notes}>
                  {active.answer.meta.notes.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              )}

              {timingTotal > 0 && (
                <div className={styles.timings} aria-label="各阶段耗时">
                  {TIMING_ORDER.filter((key) => (active.answer!.meta.timings[key] ?? 0) > 0).map((key) => (
                    <span key={key} className={styles.timingChip}>
                      {key} <span className="tnum">{active.answer!.meta.timings[key]}ms</span>
                    </span>
                  ))}
                </div>
              )}

              {active.answer.meta.mode === 'agent' && <ToolTrace trace={active.answer.meta.agent_trace} />}

              {active.answer.disclaimer && <p className={styles.disclaimer}>{active.answer.disclaimer}</p>}
            </article>
          )}
        </div>

        <footer className={styles.composer}>
          {/* 参考问题常驻：问完一个问题，下一句往往就在这些反问里 */}
          <div className={styles.prompts} aria-label="参考问题">
            <div className={styles.promptGroups}>
              <span className={styles.promptLabel}>参考问题</span>
              {PROMPT_GROUPS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={styles.promptGroup}
                  data-active={item.id === group}
                  onClick={() => setGroup(item.id)}
                >
                  {item.title}
                </button>
              ))}
            </div>
            <div className={styles.promptChips}>
              {activeGroup.items.map((item) => (
                <button
                  key={item}
                  type="button"
                  className={styles.promptChip}
                  data-boundary={activeGroup.id === 'edge'}
                  onClick={() => void send(item, mode)}
                  title={`用「${MODE_ALIAS[mode]}」模式提问`}
                >
                  {item}
                </button>
              ))}
            </div>
            {activeGroup.hint && <p className={styles.promptHint}>{activeGroup.hint}</p>}
          </div>

          <form
            className={styles.form}
            onSubmit={(event) => {
              event.preventDefault()
              void send(input, mode)
            }}
          >
            <textarea
              className={styles.input}
              rows={1}
              value={input}
              maxLength={MAX_CHARS}
              placeholder={`用「${MODE_ALIAS[mode]}」模式提问，Enter 发送，Shift + Enter 换行`}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  void send(input, mode)
                }
              }}
            />
            <div className={styles.composerFoot}>
              <span className={`${styles.counter} tnum`}>
                {[...input].length}/{MAX_CHARS}
              </span>
              <span className={styles.timeoutHint}>超时上限 {(TIMEOUT_MS[mode] / 1000).toFixed(0)}s</span>
              <button type="submit" className={styles.send} disabled={active.busy || !input.trim()}>
                {active.busy ? '查证中' : '发送'}
              </button>
            </div>
          </form>
        </footer>
      </main>

      {/* 右：依据 */}
      <aside className={styles.evidence}>
        <p className={styles.evidenceHead}>依据</p>
        {evidence.length === 0 ? (
          <p className={styles.evidenceEmpty}>
            {active.answer ? '这一问没有可展示的依据。' : '提问后，这里会列出命中的图谱关系与文献出处。'}
          </p>
        ) : (
          <>
            {graphEvidence.length > 0 && (
              <section className={styles.evidenceGroup}>
                <p className={styles.evidenceLabel}>知识图谱</p>
                {graphEvidence.map((item) => (
                  <div key={`g-${item.title}`} className={styles.evidenceItem} data-kind="graph">
                    <span className={styles.evidenceTitle}>{item.title}</span>
                    <span className={styles.evidenceDetail}>{item.detail}</span>
                  </div>
                ))}
              </section>
            )}
            {docEvidence.length > 0 && (
              <section className={styles.evidenceGroup}>
                <p className={styles.evidenceLabel}>文献</p>
                {docEvidence.map((item, index) => (
                  <div
                    key={`d-${index}`}
                    id={`ev-${index + 1}`}
                    className={styles.evidenceItem}
                    data-kind="doc"
                    data-active={activeCite === index + 1}
                  >
                    <span className={styles.evidenceTitle}>
                      {item.detail ?? `[${index + 1}]`} {prettyTitle(item.title)}
                    </span>
                    {/* 出处与标题相同时不重复显示 */}
                    {item.source && prettyTitle(item.source) !== prettyTitle(item.title) && (
                      <span className={styles.evidenceDetail}>{prettyTitle(item.source)}</span>
                    )}
                  </div>
                ))}
              </section>
            )}
          </>
        )}
      </aside>
    </div>
  )
}
