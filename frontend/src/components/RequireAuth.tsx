import type { ReactNode } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { useSession } from '../lib/session'
import styles from './RequireAuth.module.css'

type Props = {
  children: ReactNode
  /** 是否要求管理员角色。 */
  admin?: boolean
  /** 是否只允许咨询人员：管理员访问会回到管理页，而不是看到一个问答界面。 */
  member?: boolean
}

/**
 * 路由守卫：未登录跳登录页，角色不对跳到该角色自己的页面。
 */
export default function RequireAuth({ children, admin = false, member = false }: Props) {
  const { session, loading } = useSession()
  const location = useLocation()

  if (loading) {
    return <div className={styles.loading}>正在确认登录状态…</div>
  }
  if (!session) {
    const next = encodeURIComponent(location.pathname + location.search)
    return <Navigate to={`/login?next=${next}`} replace />
  }
  if (admin && session.role !== 'admin') {
    return <Navigate to="/chat" replace />
  }
  if (member && session.role === 'admin') {
    return <Navigate to="/admin" replace />
  }
  return <>{children}</>
}
