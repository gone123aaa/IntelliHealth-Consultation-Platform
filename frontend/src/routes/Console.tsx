import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import {
  ApiError,
  ask,
  clearConversations,
  deleteConversation,
  getConversation,
  listConversations,
  logout as logoutApi,
  renameConversation,
} from '../lib/api'
import { prefersReducedMotion } from '../lib/motion'
import { DEMO_PROMPTS, MODE_GUIDES, PROMPT_GROUPS, fitsMode, type ConsoleMode } from '../lib/prompts'
import { useSession } from '../lib/session'
import {
  MODE_LABELS,
  type AgentTraceItem,
  type ChatStatus,
  type ConversationItem,
  type ConversationMessage,
  type EvidenceItem,
} from '../lib/types'
import styles from './Console.module.css'

/** 界面上开放的四种模式，每种模式在会话里是一条独立线程。 */
const MODES: ConsoleMode[] = ['rag', 'graph', 'hybrid', 'agent']
const START_MODE: ConsoleMode = 'hybrid'
const MAX_CHARS = 500

function isMode(value: string | null): value is ConsoleMode {
  return value === 'rag' || value === 'graph' || value === 'hybrid' || value === 'agent'
}

/** 每个模式一条线程：切换选项卡看到的是该模式自己的对话。 */
type Threads = Record<ConsoleMode, ConversationMessage[]>

function emptyThreads(): Threads {
  return { rag: [], graph: [], hybrid: [], agent: [] }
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
/** 历史数据里可能有已下线的模式名：查不到就原样显示。 */
const MODE_LABEL_MAP: Record<string, string> = MODE_LABELS

function modeLabel(value: string | null): string {
  if (!value) return '—'
  // auto 是旧调用方与探针脚本留下的记录，界面上不提供，但列表里要能读懂
  if (value === 'auto') return '自动'
  return MODE_LABEL_MAP[value] ?? value
}

/** 左栏时间：今天只给时分，更早给月-日。 */
function shortTime(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  const now = new Date()
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate()
  return sameDay
    ? date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false })
    : `${date.getMonth() + 1}-${date.getDate()}`
}

/** 左栏按日期分组：今天 / 7 天内 / 更早，和常见聊天工具一致。 */
function dayGroup(iso: string): '今天' | '7 天内' | '更早' {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '更早'
  const now = new Date()
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const time = date.getTime()
  if (time >= startOfToday) return '今天'
  if (time >= startOfToday - 6 * 24 * 3600 * 1000) return '7 天内'
  return '更早'
}

const STATUS_LABELS: Partial<Record<ChatStatus, string>> = {
  insufficient: '依据不足',
  error: '无法回答',
}

/** 生成式回答的查询回显：默认收起，只有想核对的人会展开。 */
function CypherEcho({ cypher }: { cypher: string | null | undefined }) {
  if (!cypher) return null
  return (
    <details className={styles.cypher}>
      <summary>查看本次生成的查询</summary>
      <pre>{cypher}</pre>
    </details>
  )
}

const LOADING_HINT: Record<ConsoleMode, string> = {
  rag: '正在检索文献',
  graph: '正在查询知识图谱',
  hybrid: '正在查询图谱并检索文献',
  agent: '正在选择工具并逐条查证',
}

const CITE = /^\[(\d+)\]$/

/** 把一段文本里的 [n] 变成引用按钮；不可点击时原样输出。 */
function withCitations(segment: string, prefix: string, onCite: ((n: number) => void) | null) {
  return segment.split(/(\[\d+\])/g).map((part, index) => {
    const match = part.match(CITE)
    if (match && onCite) {
      const n = Number(match[1])
      return (
        <button
          key={`${prefix}-c${index}`}
          type="button"
          className={styles.cite}
          onClick={() => onCite(n)}
          aria-label={`查看第 ${n} 条依据`}
        >
          {n}
        </button>
      )
    }
    return <span key={`${prefix}-t${index}`}>{part}</span>
  })
}

function renderAnswer(text: string, onCite: ((n: number) => void) | null, keyPrefix: string) {
  const sentences = text.match(/[^。！？\n]+[。！？]?/g) ?? [text]
  return sentences.map((sentence, index) => (
    <span
      key={`${keyPrefix}-s-${index}`}
      className={styles.sentence}
      // 只有第一段做入场：答案一到就能读，后面不再动
      data-first={index === 0}
    >
      {withCitations(sentence, `${keyPrefix}-s${index}`, onCite)}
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
 * 列表为空时要明确说出来——那说明模型没真的调工具，而是回到了固定编排。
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

  const [conversations, setConversations] = useState<ConversationItem[]>([])
  const [conversationId, setConversationId] = useState<string | null>(null)
  /**
   * 当前会话锁定的检索方式。服务端保证一个会话只有一种模式：
   * 它由首问决定，切到别的模式提问会新建会话，所以这里要和 `mode` 分开存。
   */
  const [conversationMode, setConversationMode] = useState<ConsoleMode | null>(null)
  const [threads, setThreads] = useState<Threads>(emptyThreads)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState<Partial<Record<ConsoleMode, boolean>>>({})
  const [pending, setPending] = useState<Partial<Record<ConsoleMode, string>>>({})
  const [errors, setErrors] = useState<Partial<Record<ConsoleMode, string>>>({})
  const [slow, setSlow] = useState<Partial<Record<ConsoleMode, boolean>>>({})
  const [activeCite, setActiveCite] = useState<{ message: number; n: number } | null>(null)
  /** 依据折叠块的展开状态：键是消息 id；未记录时按状态取默认（依据不足/报错默认展开） */
  const [openEvidence, setOpenEvidence] = useState<Record<number, boolean>>({})
  const [atBottom, setAtBottom] = useState(true)
  const [hasNewAnswer, setHasNewAnswer] = useState(false)
  const threadRef = useRef<HTMLDivElement>(null)
  const [group, setGroup] = useState(PROMPT_GROUPS[0].id)
  /** 参考问题默认给「本模式的演示题」，按能力分组是第二视图 */
  const [promptView, setPromptView] = useState<'mode' | 'groups'>('mode')
  /** 对话开始后参考问题不再常驻，改成输入框上方一个可开合的面板 */
  const [promptsOpen, setPromptsOpen] = useState(false)
  const [railError, setRailError] = useState<string | null>(null)
  /** 左栏搜索：会话最多 50 条，前端过滤就够，不打后端 */
  const [railQuery, setRailQuery] = useState('')
  /** 行内「⋯」展开的是哪一条；同一时间只开一个 */
  const [railMenu, setRailMenu] = useState<string | null>(null)
  const { session, setSession } = useSession()
  const navigate = useNavigate()

  const abortRefs = useRef<Partial<Record<ConsoleMode, AbortController>>>({})
  const nonceRef = useRef<Partial<Record<ConsoleMode, number>>>({})

  const patch = useCallback((target: ConsoleMode, next: Partial<{ busy: boolean; pending: string; error: string | undefined; slow: boolean }>) => {
    if (next.busy !== undefined) setBusy((prev) => ({ ...prev, [target]: next.busy }))
    if (next.pending !== undefined) setPending((prev) => ({ ...prev, [target]: next.pending }))
    if (next.slow !== undefined) setSlow((prev) => ({ ...prev, [target]: next.slow }))
    if ('error' in next) setErrors((prev) => ({ ...prev, [target]: next.error }))
  }, [])

  const refreshList = useCallback(async () => {
    try {
      const value = await listConversations()
      setConversations(value.items)
    } catch (error) {
      setRailError(error instanceof ApiError ? error.message : '会话列表读取失败')
    }
  }, [])

  const openConversation = useCallback(
    async (id: string) => {
      const detail = await getConversation(id)
      const next = emptyThreads()
      for (const message of detail.messages) {
        if (isMode(message.mode)) next[message.mode].push(message)
      }
      setThreads(next)
      setConversationId(id)
      setActiveCite(null)
      setOpenEvidence({})
      // 打开一条历史会话直接落到最新一屏，而不是顶部
      window.requestAnimationFrame(() => {
        if (threadRef.current) threadRef.current.scrollTop = threadRef.current.scrollHeight
        setAtBottom(true)
        setHasNewAnswer(false)
      })
      // 点开就落到这条会话自己的检索方式上：否则中栏是别的模式的空线程，看起来像「点了没反应」
      const locked = isMode(detail.mode ?? null) ? (detail.mode as ConsoleMode) : null
      setConversationMode(locked)
      if (locked) {
        setParams(
          (prev) => {
            const search = new URLSearchParams(prev)
            search.set('mode', locked)
            return search
          },
          { replace: true },
        )
      }
    },
    [setParams],
  )

  const startNewConversation = useCallback(() => {
    setConversationId(null)
    setConversationMode(null)
    setThreads(emptyThreads())
    setActiveCite(null)
    setOpenEvidence({})
    setInput('')
    setAtBottom(true)
    setHasNewAnswer(false)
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
      const alive = () => nonceRef.current[target] === nonce
      const slowTimer = window.setTimeout(() => {
        if (alive()) patch(target, { slow: true })
      }, 2500)

      setInput('')
      patch(target, { pending: question, error: undefined, busy: true, slow: false })
      // 发送即回到底部：这一问的答案就是接下来要看的东西，不留在历史位置
      if (threadRef.current) {
        threadRef.current.scrollTop = threadRef.current.scrollHeight
        setAtBottom(true)
        setHasNewAnswer(false)
      }

      // 会话锁定单一模式：换到别的模式提问不是"续写"，而是新开一个会话
      const keepsThread = conversationMode === null || conversationMode === target
      const targetConversationId = keepsThread ? conversationId : null

      try {
        const response = await ask(question, target, {
          conversationId: targetConversationId,
          signal: controller.signal,
        })
        if (!alive()) return
        const nextId = response.conversation_id ?? targetConversationId
        if (nextId) {
          // 以服务端为准重新拉取：消息 id、改写后的问题、证据都在那边
          await openConversation(nextId)
        }
        void refreshList()
      } catch (caught) {
        if (!alive()) return
        const apiError = caught instanceof ApiError ? caught : new ApiError('请求失败', 'unknown', 0)
        if (apiError.code === 'aborted') return
        if (apiError.httpStatus === 401) {
          setSession(null)
          navigate(`/login?next=${encodeURIComponent('/chat')}`, { replace: true })
          return
        }
        patch(target, { error: apiError.message })
      } finally {
        window.clearTimeout(slowTimer)
        if (alive()) patch(target, { busy: false, slow: false })
        if (abortRefs.current[target] === controller) delete abortRefs.current[target]
      }
    },
    [conversationId, conversationMode, navigate, openConversation, patch, refreshList, setSession],
  )

  // 首屏拉一次会话列表
  useEffect(() => {
    void refreshList()
  }, [refreshList])

  // 工具模式已下线过一阵：老链接带着 ?mode=agent 之类的值时要纠正
  useEffect(() => {
    const raw = params.get('mode')
    if (raw && !isMode(raw)) {
      const next = new URLSearchParams(params)
      next.set('mode', START_MODE)
      setParams(next, { replace: true })
    }
  }, [params, setParams])

  const switchMode = (next: ConsoleMode) => {
    if (next === mode) return
    setActiveCite(null)
    const search = new URLSearchParams(params)
    search.set('mode', next)
    setParams(search, { replace: true })
  }

  const tryOpen = async (id: string) => {
    setRailError(null)
    try {
      await openConversation(id)
    } catch (error) {
      setRailError(error instanceof ApiError ? error.message : '会话读取失败')
    }
  }

  const rename = async (item: ConversationItem) => {
    const title = window.prompt('会话名称', item.title)
    if (!title || !title.trim()) return
    try {
      await renameConversation(item.id, title.trim())
      await refreshList()
    } catch (error) {
      setRailError(error instanceof ApiError ? error.message : '重命名失败')
    }
  }

  const remove = async (item: ConversationItem) => {
    if (!window.confirm(`删除会话「${item.title}」？消息会一起删除。`)) return
    try {
      await deleteConversation(item.id)
      if (conversationId === item.id) startNewConversation()
      await refreshList()
    } catch (error) {
      setRailError(error instanceof ApiError ? error.message : '删除失败')
    }
  }

  const clearAll = async () => {
    const count = conversations.length
    if (count === 0) return
    if (!window.confirm(`清空 ${count} 条会话？消息会一起删除，不可恢复。`)) return
    try {
      await clearConversations()
      startNewConversation()
      await refreshList()
    } catch (error) {
      setRailError(error instanceof ApiError ? error.message : '清空失败')
    }
  }

  /** 左栏：先按关键词过滤，再按日期分组；空组不渲染 */
  const railGroups = useMemo(() => {
    const keyword = railQuery.trim().toLowerCase()
    const visible = keyword
      ? conversations.filter((item) => item.title.toLowerCase().includes(keyword))
      : conversations
    const order = ['今天', '7 天内', '更早'] as const
    return order
      .map((label) => ({ label, items: visible.filter((item) => dayGroup(item.updated_at) === label) }))
      .filter((group) => group.items.length > 0)
  }, [conversations, railQuery])

  const messages = threads[mode]
  const isBusy = Boolean(busy[mode])
  const error = errors[mode]
  /** 已打开的会话锁着一种模式；切到别的模式时会提示「这一问会开新会话」 */
  const modeConflict = conversationId !== null && conversationMode !== null && conversationMode !== mode
  const guide = MODE_GUIDES[mode]
  /** 空态：没有消息、没有请求、没有错误——输入框居中，像新开的一张纸 */
  const isEmpty = messages.length === 0 && !isBusy && !error
  const activeGroup = PROMPT_GROUPS.find((item) => item.id === group) ?? PROMPT_GROUPS[0]
  // 当前模式走不通的那几条排到第二段：点了照样发，失败由平台自己说明
  const usablePrompts = activeGroup.items.filter((item) => fitsMode(item, mode))
  const blockedPrompts = activeGroup.items.filter((item) => !fitsMode(item, mode))
  const blockedNote =
    mode === 'graph'
      ? '图谱按疾病组织，只认「某病有哪些症状 / 用药 / 饮食 / 检查 / 科室」这类关系；下面这几条它答不到。'
      : '文献库里没有这个话题，换到别的模式也不一定能答。'

  // --- 吸底：距底 40px 内算「在底部」，只有本来就在底部时才自动跟随 ---
  const STICK_THRESHOLD = 40

  const scrollToBottom = useCallback((smooth = false) => {
    const box = threadRef.current
    if (!box) return
    const top = box.scrollHeight
    if (smooth && !prefersReducedMotion()) {
      box.scrollTo({ top, behavior: 'smooth' })
    } else {
      box.scrollTop = top
    }
    setAtBottom(true)
    setHasNewAnswer(false)
  }, [])

  const handleThreadScroll = useCallback(() => {
    const box = threadRef.current
    if (!box) return
    const near = box.scrollHeight - box.scrollTop - box.clientHeight < STICK_THRESHOLD
    setAtBottom(near)
    if (near) setHasNewAnswer(false)
  }, [])

  // 新内容进来：在底部就跟到底，不在底部只点亮「回到底部」上的点，不打扰阅读
  useEffect(() => {
    if (atBottom) scrollToBottom()
    else if (messages.length > 0 || isBusy) setHasNewAnswer(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages.length, isBusy])

  /** 依据折叠默认值：依据不足与报错默认展开，正常回答收起 */
  const evidenceOpen = (message: ConversationMessage) =>
    openEvidence[message.id] ?? (message.status === 'insufficient' || message.status === 'error')

  const toggleEvidence = (message: ConversationMessage) => {
    setOpenEvidence((prev) => ({ ...prev, [message.id]: !evidenceOpen(message) }))
  }

  const focusEvidence = (message: ConversationMessage, n: number) => {
    setOpenEvidence((prev) => ({ ...prev, [message.id]: true }))
    setActiveCite({ message: message.id, n })
    // 等折叠块展开后再滚，否则量到的是收起时的高度
    window.requestAnimationFrame(() => {
      const target = document.getElementById(`ev-${message.id}-${n}`)
      target?.scrollIntoView({
        block: 'nearest',
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      })
    })
  }

  /** 点一枚参考问题：先收起面板再发（对话开始后面板是浮层） */
  const sendPrompt = (text: string) => {
    setPromptsOpen(false)
    void send(text, mode)
  }

  /** 视图切换：演示题（默认）/ 按能力分组 */
  const promptViewSwitch = (
    <div className={styles.promptGroups} role="tablist" aria-label="参考问题视图">
      {(
        [
          ['mode', '演示题'],
          ['groups', '按能力'],
        ] as const
      ).map(([value, label]) => (
        <button
          key={value}
          type="button"
          role="tab"
          aria-selected={promptView === value}
          className={styles.promptGroup}
          data-active={promptView === value}
          onClick={() => setPromptView(value)}
        >
          {label}
        </button>
      ))}
    </div>
  )

  /**
   * 演示题视图：当前模式的 4 条（配对那条显示成两枚），下面是「这一题看哪里」。
   *
   * 为什么把 `watch` 铺开而不是塞进 tooltip：现场讲解时没人会去悬停等提示，
   * 而这一列正是「这个模式到底演示了什么」的答案。
   */
  const demoItems = DEMO_PROMPTS[mode]
  const demoLead = demoItems.filter((item) => !item.bonus)
  const demoBonus = demoItems.filter((item) => item.bonus)
  const ORDINALS = ['①', '②', '③', '④', '⑤']
  const hasFollowUp = demoLead.some((item) => item.follow_up)
  const demoNode = (
    <div className={styles.prompts} aria-label="演示题">
      <div className={styles.demoChips}>
        {demoLead.map((item, index) => (
          <div key={item.text} className={styles.demoRow}>
            <button
              type="button"
              className={styles.promptChip}
              onClick={() => sendPrompt(item.text)}
              title={item.watch}
            >
              <span className={styles.demoOrdinal}>{ORDINALS[index]}</span>
              {item.text}
            </button>
            {item.follow_up && (
              <>
                <span className={styles.demoArrow} aria-hidden="true">→</span>
                <button
                  type="button"
                  className={styles.promptChip}
                  data-follow="true"
                  onClick={() => sendPrompt(item.follow_up as string)}
                  title="接着上一句问：先点左边那条"
                >
                  {item.follow_up}
                </button>
              </>
            )}
          </div>
        ))}
      </div>
      {hasFollowUp && (
        <p className={styles.promptHint}>带 → 的两枚要连着点：先点前一条，再点后一条。</p>
      )}
      <ol className={styles.demoNotes}>
        {demoLead.map((item, index) => (
          <li key={item.text}>
            <span className={styles.demoOrdinal}>{ORDINALS[index]}</span>
            {item.watch}
          </li>
        ))}
      </ol>
      {demoBonus.length > 0 && (
        <div className={styles.demoBonus}>
          <p className={styles.promptHint}>备选（不在这 4 条主线上）</p>
          {demoBonus.map((item) => (
            <button
              key={item.text}
              type="button"
              className={styles.promptChip}
              data-blocked="true"
              onClick={() => sendPrompt(item.text)}
              title={item.watch}
            >
              {item.text}
            </button>
          ))}
        </div>
      )}
    </div>
  )

  /** 按能力分组：原来那套九组参考问题 */
  const groupsNode = (
    <div className={styles.prompts} aria-label="参考问题">
      <div className={styles.promptGroups}>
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
        {usablePrompts.map((item) => (
          <button
            key={item.text}
            type="button"
            className={styles.promptChip}
            data-boundary={activeGroup.id === 'edge'}
            onClick={() => {
              setPromptsOpen(false)
              void send(item.text, mode)
            }}
            title={`用「${MODE_ALIAS[mode]}」模式提问`}
          >
            {item.text}
          </button>
        ))}
      </div>
      {blockedPrompts.length > 0 && (
        <div className={styles.promptBlocked}>
          <p className={styles.promptBlockedNote}>{blockedNote}</p>
          <div className={styles.promptChips}>
            {blockedPrompts.map((item) => (
              <button
                key={item.text}
                type="button"
                className={styles.promptChip}
                data-blocked="true"
                onClick={() => {
                  setPromptsOpen(false)
                  void send(item.text, mode)
                }}
                title={item.why ?? `用「${MODE_ALIAS[mode]}」模式提问`}
              >
                {item.text}
              </button>
            ))}
          </div>
        </div>
      )}
      {activeGroup.hint && <p className={styles.promptHint}>{activeGroup.hint}</p>}
    </div>
  )

  /** 参考问题：空态直接铺开；对话开始后收进下面这个可开合的面板 */
  const promptsNode = (
    <div className={styles.promptWrap}>
      {promptViewSwitch}
      {promptView === 'mode' ? demoNode : groupsNode}
    </div>
  )

  /** 四个模式：从顶栏搬到输入框上方，和「这一次怎么问」贴在一起（Q2=A） */
  const modeBar = (
    <div className={styles.modeBar} role="group" aria-label="回答模式">
      {MODES.map((item) => (
        <button
          key={item}
          type="button"
          aria-pressed={mode === item}
          className={styles.modeTab}
          data-active={mode === item}
          data-has-answer={threads[item].length > 0}
          onClick={() => switchMode(item)}
          title={MODE_GUIDES[item].title}
        >
          {MODE_ALIAS[item]}
        </button>
      ))}
    </div>
  )

  /** 输入卡：空态居中出现，对话开始后贴底常驻（Q15=A） */
  const composerNode = (
    <form
      className={styles.composer}
      onSubmit={(event) => {
        event.preventDefault()
        void send(input, mode)
      }}
    >
      {modeConflict && (
        <p className={styles.modeHint}>
          当前会话是「{modeLabel(conversationMode)}」；在「{MODE_ALIAS[mode]}」提问会新建一个会话。
        </p>
      )}
      <div className={styles.composerCard}>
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
          {isBusy ? (
            <button type="button" className={styles.send} onClick={() => abortRefs.current[mode]?.abort()}>
              停止
            </button>
          ) : (
            <button type="submit" className={styles.send} disabled={!input.trim()} aria-label="发送">
              ↑
            </button>
          )}
        </div>
      </div>
    </form>
  )

  /** 对话开始后的参考问题面板：从输入框上方展开，讲完随手关掉 */
  const promptSheet = (
    <section
      className={styles.promptSheet}
      role="dialog"
      aria-label="参考问题"
      onKeyDown={(event) => {
        if (event.key === 'Escape') setPromptsOpen(false)
      }}
    >
      <div className={styles.promptSheetHead}>
        <div>
          <p className={styles.promptSheetTitle}>
            {MODE_ALIAS[mode]}模式 · {guide.title}
          </p>
          <p className={styles.promptSheetLead}>{guide.lead}</p>
        </div>
        <button
          type="button"
          className={styles.promptSheetClose}
          onClick={() => setPromptsOpen(false)}
          aria-label="收起参考问题"
        >
          收起
        </button>
      </div>
      {promptsNode}
    </section>
  )

  return (
    <div className={styles.page}>
      {/* 左：会话（搜索 + 日期分组 + 行内 ⋯） */}
      <aside className={styles.rail}>
        <button type="button" className={styles.newChat} onClick={startNewConversation}>
          + 新建对话
        </button>

        <div className={styles.railSearchWrap}>
          <input
            className={styles.railSearch}
            type="search"
            placeholder="搜索会话"
            value={railQuery}
            onChange={(event) => setRailQuery(event.target.value)}
            aria-label="搜索会话"
          />
        </div>

        <div className={styles.railHead}>
          <span className={styles.railCount}>
            会话 {railGroups.reduce((sum, group) => sum + group.items.length, 0)} 条
          </span>
          <span className={styles.railActions}>
            <button
              type="button"
              className={styles.railDanger}
              onClick={() => void clearAll()}
              disabled={conversations.length === 0}
              title="清空我的全部会话，消息一起删除"
            >
              清空
            </button>
            <button type="button" className={styles.railClear} onClick={() => void refreshList()}>
              刷新
            </button>
          </span>
        </div>

        {railError && <p className={styles.railError}>{railError}</p>}

        {railGroups.map((group) => (
          <section key={group.label} className={styles.railGroup}>
            <p className={styles.railGroupTitle}>{group.label}</p>
            {group.items.map((item) => (
              <div
                key={item.id}
                className={styles.convRow}
                data-active={item.id === conversationId}
                onMouseLeave={() => setRailMenu((open) => (open === item.id ? null : open))}
              >
                <button type="button" className={styles.convItem} onClick={() => void tryOpen(item.id)}>
                  <span className={styles.convTitle}>{item.title}</span>
                  <span className={styles.convMeta}>
                    <span className={styles.convMetaText}>
                      {item.message_count} 条 · {shortTime(item.updated_at)}
                    </span>
                    {item.mode && <span className={styles.convMetaMode}>{modeLabel(item.mode)}</span>}
                  </span>
                </button>
                <button
                  type="button"
                  className={styles.convMore}
                  aria-label={`管理会话「${item.title}」`}
                  aria-expanded={railMenu === item.id}
                  onClick={() => setRailMenu((open) => (open === item.id ? null : item.id))}
                >
                  ⋯
                </button>
                {railMenu === item.id && (
                  <div className={styles.convMenu} role="menu">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setRailMenu(null)
                        void rename(item)
                      }}
                    >
                      重命名
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className={styles.convMenuDanger}
                      onClick={() => {
                        setRailMenu(null)
                        void remove(item)
                      }}
                    >
                      删除
                    </button>
                  </div>
                )}
              </div>
            ))}
          </section>
        ))}

        {conversations.length === 0 && <p className={styles.railEmpty}>还没有会话，直接提问就会新建一个。</p>}
        {conversations.length > 0 && railGroups.length === 0 && (
          <p className={styles.railEmpty}>没有匹配「{railQuery.trim()}」的会话。</p>
        )}
      </aside>

      {/* 中：对话（单栏，依据收进各自答案下方） */}
      <main className={styles.main} data-empty={isEmpty}>
        <header className={styles.topbar}>
          <div className={styles.topLeft}>
            <Link to="/" className={styles.homeLink}>
              大健康 AI 智能问述平台
            </Link>
            <span className={styles.statusDot} data-state={isBusy ? 'busy' : 'idle'} aria-hidden="true" />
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

        {isEmpty ? (
          <div className={styles.stage}>
            <div className={styles.stageInner}>
              <h1 className={styles.greeting}>今天想问点什么？</h1>
              <p className={styles.greetingSub}>
                {MODE_ALIAS[mode]}模式 · {guide.title}
              </p>
              {promptsNode}
              {modeBar}
              {composerNode}
              <p className={styles.disclaimer}>回答会标出依据；查不到会直说，不编。</p>
            </div>
          </div>
        ) : (
          <div className={styles.thread} ref={threadRef} onScroll={handleThreadScroll}>
            <div className={styles.column}>
              {messages.map((message) =>
                message.role === 'user' ? (
                  <div key={`q-${message.id}`} className={styles.userRow}>
                    <p className={styles.userText}>{message.text}</p>
                  </div>
                ) : (
                  <article
                    key={`a-${message.id}`}
                    className={styles.answer}
                    data-status={message.status ?? 'ok'}
                  >
                    <div className={styles.answerHead}>
                      <span className={`${styles.answerMeta} tnum`}>{modeLabel(message.mode)}</span>
                      {message.status && STATUS_LABELS[message.status] && (
                        <span className={styles.answerMeta} data-kind={`status-${message.status}`}>
                          {STATUS_LABELS[message.status]}
                        </span>
                      )}
                      <span className={`${styles.answerElapsed} tnum`}>{message.elapsed_ms} ms</span>
                    </div>

                    <p className={styles.answerText}>
                      {renderAnswer(
                        message.text,
                        (n) => focusEvidence(message, n),
                        `a${message.id}`,
                      )}
                    </p>

                    {message.resolved_question && (
                      <p className={styles.resolved}>理解成：{message.resolved_question}</p>
                    )}

                    {message.notes.length > 0 && (
                      <ul className={styles.notes}>
                        {message.notes.map((note) => (
                          <li key={note}>{note}</li>
                        ))}
                      </ul>
                    )}

                    {message.mode === 'agent' && <ToolTrace trace={message.agent_trace} />}

                    <CypherEcho cypher={message.cypher} />

                    {message.evidence.length > 0 && (
                      <section className={styles.evidenceFold}>
                        <button
                          type="button"
                          className={styles.evidenceToggle}
                          aria-expanded={evidenceOpen(message)}
                          onClick={() => toggleEvidence(message)}
                        >
                          依据 {message.evidence.length} 条
                          <span className={styles.evidenceChevron} data-open={evidenceOpen(message)} />
                        </button>
                        {evidenceOpen(message) && (
                          <div className={styles.evidenceBody}>
                            {message.evidence.some((item) => stageOf(item) === 'graph') && (
                              <div className={styles.evidenceGroup}>
                                <p className={styles.evidenceLabel}>知识图谱</p>
                                {message.evidence
                                  .filter((item) => stageOf(item) === 'graph')
                                  .map((item) => (
                                    <div key={`g-${item.title}`} className={styles.evidenceItem} data-kind="graph">
                                      <span className={styles.evidenceTitle}>{item.title}</span>
                                      <span className={styles.evidenceDetail}>{item.detail}</span>
                                    </div>
                                  ))}
                              </div>
                            )}
                            {message.evidence.some((item) => stageOf(item) === 'rag') && (
                              <div className={styles.evidenceGroup}>
                                <p className={styles.evidenceLabel}>文献</p>
                                {message.evidence
                                  .filter((item) => stageOf(item) === 'rag')
                                  .map((item, index) => {
                                    const n = index + 1
                                    const active = activeCite?.message === message.id && activeCite?.n === n
                                    return (
                                      <div
                                        key={`d-${index}`}
                                        id={`ev-${message.id}-${n}`}
                                        className={styles.evidenceItem}
                                        data-kind="doc"
                                        data-active={active}
                                      >
                                        <span className={styles.evidenceTitle}>
                                          {item.detail ?? `[${n}]`} {prettyTitle(item.title)}
                                        </span>
                                        {item.source && prettyTitle(item.source) !== prettyTitle(item.title) && (
                                          <span className={styles.evidenceDetail}>{prettyTitle(item.source)}</span>
                                        )}
                                      </div>
                                    )
                                  })}
                              </div>
                            )}
                          </div>
                        )}
                      </section>
                    )}
                  </article>
                ),
              )}

              {isBusy && (
                <div className={styles.pending}>
                  <p className={styles.pendingQ}>{pending[mode]}</p>
                  <p className={styles.pendingHint}>
                    {LOADING_HINT[mode]}
                    {slow[mode] ? '——首次会加载本地模型，可能需要二十秒' : ''}
                  </p>
                  <div className={styles.skeleton} />
                  <div className={styles.skeleton} />
                </div>
              )}

              {error && !isBusy && (
                <div className={styles.errorBox} role="alert">
                  <p>{error}</p>
                  <button type="button" onClick={() => void send(pending[mode] ?? '', mode)}>
                    重试
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {!isEmpty && (
          <footer className={styles.composerBar}>
            {!atBottom && (
              <button
                type="button"
                className={styles.backToBottom}
                onClick={() => scrollToBottom(true)}
                aria-label="回到底部"
              >
                回到底部
                {hasNewAnswer && <span className={styles.backDot} aria-hidden="true" />}
              </button>
            )}
            {promptsOpen && promptSheet}
            <div className={styles.composerInner}>
              <div className={styles.barRow}>
                {modeBar}
                <button
                  type="button"
                  className={styles.promptTrigger}
                  aria-expanded={promptsOpen}
                  onClick={() => setPromptsOpen((open) => !open)}
                  title="看看这套问法能怎么问"
                >
                  参考问题
                </button>
              </div>
              {composerNode}
            </div>
          </footer>
        )}
      </main>
    </div>
  )
}
