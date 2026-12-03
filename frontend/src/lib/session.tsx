import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { me as fetchMe } from './api'
import type { Session } from './types'

type SessionState = {
  session: Session | null
  loading: boolean
  setSession: (session: Session | null) => void
}

const SessionContext = createContext<SessionState>({
  session: null,
  loading: true,
  setSession: () => undefined,
})

/**
 * 全局会话。只在 App 的非门槛分支里挂载，门槛页不会触发 /v1/auth/me。
 */
export function SessionProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let alive = true
    fetchMe()
      .then((value) => {
        if (alive) setSession(value)
      })
      .catch(() => {
        // 网络失败按未登录处理，页面自己会给出提示
      })
      .finally(() => {
        if (alive) setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [])

  return (
    <SessionContext.Provider value={{ session, loading, setSession }}>{children}</SessionContext.Provider>
  )
}

export function useSession(): SessionState {
  return useContext(SessionContext)
}
