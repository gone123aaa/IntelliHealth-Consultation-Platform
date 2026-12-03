import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

/**
 * 兜底错误边界：动效或渲染崩掉时给出可读提示，而不是整页白屏。
 */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // 控制台保留完整信息，便于排查；界面上不展示堆栈
    console.error('[ui] render failed', error, info.componentStack)
  }

  render(): ReactNode {
    if (!this.state.error) return this.props.children
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'grid',
          alignContent: 'center',
          justifyItems: 'center',
          gap: '16px',
          padding: '48px',
          background: '#0F1B18',
          color: '#F6F1E6',
          textAlign: 'center',
        }}
      >
        <p style={{ fontFamily: 'var(--font-serif)', fontSize: 28 }}>页面出了点问题</p>
        <p style={{ color: '#8C9A93', maxWidth: '44ch' }}>
          刷新可以重试。如果反复出现，请把浏览器控制台的报错发给开发。
        </p>
        <button
          onClick={() => window.location.reload()}
          style={{
            border: '1px solid rgba(246,241,230,.24)',
            borderRadius: 2,
            padding: '10px 20px',
          }}
        >
          刷新页面
        </button>
      </div>
    )
  }
}
