import { useState } from 'react'
import { Link, Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { ApiError, login } from '../lib/api'
import { useSession } from '../lib/session'
import styles from './Login.module.css'

export default function Login() {
  const { session, loading, setSession } = useSession()
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const next = params.get('next')

  // 已登录就不该停在登录页
  if (!loading && session) {
    return <Navigate to={next || (session.role === 'admin' ? '/admin' : '/chat')} replace />
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    setError(null)
    try {
      const value = await login(username.trim(), password)
      setSession(value)
      navigate(next || (value.role === 'admin' ? '/admin' : '/chat'), { replace: true })
    } catch (caught) {
      if (caught instanceof ApiError) {
        if (caught.code === 'network_error') setError('无法连接服务，请确认后端已启动。')
        else if (caught.code === 'auth_not_configured') setError('登录尚未配置，请联系系统管理员。')
        else if (caught.code === 'bad_credentials') setError('账号或密码不正确。')
        else setError(caught.message)
      } else {
        setError('登录失败，请稍后再试。')
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className={styles.page}>
      {/* 左：一张安静的画面，把「这是什么地方」说在表单之前 */}
      <section className={styles.scene} aria-hidden="true">
        <img className={styles.sceneImage} src="/media/scene-herbs.webp" alt="" />
        <div className={styles.sceneVeil} />
        <div className={styles.sceneText}>
          <p className={styles.sceneKicker}>企业健康咨询 · 内部平台</p>
          <p className={styles.sceneLine}>问得清楚，答得有据。</p>
          <p className={styles.sceneSub}>图谱给事实，文献给解释——每一句建议背后都能翻回原文。</p>
        </div>
      </section>

      {/* 右：表单 */}
      <section className={styles.panel}>
        <Link to="/" className={styles.brand}>
          大健康 AI 智能问述平台
        </Link>

        <form className={styles.card} onSubmit={submit}>
          <h1 className={styles.title}>登录</h1>
          <p className={styles.lead}>使用企业分配的账号进入平台。</p>

          <label className={styles.field}>
            <span>账号</span>
            <input
              name="username"
              autoComplete="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              required
            />
          </label>

          <label className={styles.field}>
            <span>密码</span>
            <input
              name="password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
            />
          </label>

          {error && (
            <p className={styles.error} role="alert">
              {error}
            </p>
          )}

          <button type="submit" className={styles.submit} disabled={busy}>
            {busy ? '正在登录…' : '登录'}
          </button>

          <div className={styles.demo}>
            <p className={styles.demoTitle}>演示账号（点击填入）</p>
            <button
              type="button"
              className={styles.demoRow}
              onClick={() => {
                setUsername('consultant')
                setPassword('Consult@2026')
                setError(null)
              }}
            >
              <span className={styles.demoRole}>咨询人员</span>
              <span className={styles.demoCred}>consultant / Consult@2026</span>
            </button>
            <button
              type="button"
              className={styles.demoRow}
              onClick={() => {
                setUsername('admin')
                setPassword('Admin@2026')
                setError(null)
              }}
            >
              <span className={styles.demoRole}>系统管理员</span>
              <span className={styles.demoCred}>admin / Admin@2026</span>
            </button>
          </div>

          <p className={styles.note}>
            本平台仅向企业内部人员开放，账号由系统管理员分配；不提供自助注册与找回密码。
            提问记录会用于改进检索效果，仅系统管理员可见，并可随时清空。
            演示账号只用于验收演示，正式环境请改用强口令。
          </p>
        </form>

        <Link to="/" className={styles.back}>
          返回首页
        </Link>
      </section>
    </div>
  )
}
