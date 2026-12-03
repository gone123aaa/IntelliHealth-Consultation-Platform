import type { ChatMode } from './types'

export interface HistoryEntry {
  q: string
  mode: ChatMode
  at: number
}

const KEY = 'health-qa.history.v1'
const LIMIT = 20

/** 读取历史；损坏时返回空数组，不让它拖垮界面。 */
export function loadHistory(): HistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter((item): item is HistoryEntry => {
        if (typeof item !== 'object' || item === null) return false
        const entry = item as HistoryEntry
        return typeof entry.q === 'string' && typeof entry.at === 'number'
      })
      .slice(0, LIMIT)
  } catch {
    return []
  }
}

/** 追加一条历史（同问题同模式去重），只保留最近 20 条。 */
export function pushHistory(entry: HistoryEntry): HistoryEntry[] {
  const next = [entry, ...loadHistory().filter((item) => !(item.q === entry.q && item.mode === entry.mode))].slice(
    0,
    LIMIT,
  )
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next))
  } catch {
    // 存储配额满或隐私模式下静默失败：历史是增强项，不是主功能
  }
  return next
}

export function clearHistory(): void {
  try {
    window.localStorage.removeItem(KEY)
  } catch {
    // 同上
  }
}

/** 按「今日 / 更早」分组，供左栏渲染。 */
export function groupByDay(entries: HistoryEntry[]): Array<{ label: string; items: HistoryEntry[] }> {
  const startOfToday = new Date()
  startOfToday.setHours(0, 0, 0, 0)
  const today: HistoryEntry[] = []
  const earlier: HistoryEntry[] = []
  for (const entry of entries) {
    if (entry.at >= startOfToday.getTime()) today.push(entry)
    else earlier.push(entry)
  }
  return [
    { label: '今日', items: today },
    { label: '更早', items: earlier },
  ].filter((group) => group.items.length > 0)
}
