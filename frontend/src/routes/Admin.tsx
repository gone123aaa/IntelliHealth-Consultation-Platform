/**
 * 管理控制台：左侧栏 + 五个页面。
 *
 * 之前是五张卡片往下堆，重建与健康检查混在一起；现在拆成「概览 / 文献 / 配置 /
 * 问答记录 / 异常日志」五页——每一页回答一个问题，不再靠滚动找入口。
 * 页面用 `?tab=` 记住，刷新与分享链接都落在同一页。
 */

import { useNavigate, useSearchParams } from 'react-router-dom'
import { logout as logoutApi } from '../lib/api'
import { useSession } from '../lib/session'
import styles from './Admin.module.css'
import Documents from './admin/Documents'
import Errors from './admin/Errors'
import Overview from './admin/Overview'
import Records from './admin/Records'
import Settings from './admin/Settings'

const TABS = [
  { id: 'overview', label: '概览', hint: '运行状态：浅检与深度检测' },
  { id: 'documents', label: '文献', hint: '上传暂存区：只收文件，不入库' },
  { id: 'settings', label: '配置', hint: '白名单内的参数可在线修改' },
  { id: 'records', label: '问答记录', hint: '找「答不了」的问题，按状态与模式筛' },
  { id: 'errors', label: '异常日志', hint: '系统故障与内容拦截' },
] as const

type TabId = (typeof TABS)[number]['id']

function isTab(value: string | null): value is TabId {
  return TABS.some((item) => item.id === value)
}

export default function Admin() {
  const { session, setSession } = useSession()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const raw = params.get('tab')
  const tab: TabId = isTab(raw) ? raw : 'overview'
  const active = TABS.find((item) => item.id === tab) ?? TABS[0]

  async function doLogout() {
    try {
      await logoutApi()
    } finally {
      setSession(null)
      navigate('/', { replace: true })
    }
  }

  return (
    <div className={styles.shell}>
      <aside className={styles.rail}>
        <div className={styles.railHead}>
          <p className={styles.railBrand}>管理控制台</p>
          <p className={styles.railSub}>内部试运行</p>
        </div>

        <nav className={styles.railNav} aria-label="管理端导航">
          {TABS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={styles.navItem}
              data-active={item.id === tab}
              aria-current={item.id === tab ? 'page' : undefined}
              onClick={() => {
                const next = new URLSearchParams(params)
                next.set('tab', item.id)
                setParams(next, { replace: true })
              }}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className={styles.railFoot}>
          <span className={styles.railUser}>
            {session?.username} · {session?.role_label}
          </span>
          <button type="button" className={styles.railLogout} onClick={() => void doLogout()}>
            退出登录
          </button>
        </div>
      </aside>

      <main className={styles.main}>
        <header className={styles.topbar}>
          <div>
            <h1 className={styles.title}>{active.label}</h1>
            <p className={styles.subtitle}>{active.hint}</p>
          </div>
        </header>

        <div className={styles.content}>
          {tab === 'overview' && <Overview />}
          {tab === 'documents' && <Documents />}
          {tab === 'settings' && <Settings />}
          {tab === 'records' && <Records />}
          {tab === 'errors' && <Errors />}
        </div>
      </main>
    </div>
  )
}
