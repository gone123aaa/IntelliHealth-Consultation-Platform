import { lazy, Suspense, useState } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import DesktopGate from './components/DesktopGate'
import ErrorBoundary from './components/ErrorBoundary'
import RequireAuth from './components/RequireAuth'
import { SessionProvider } from './lib/session'
import { readBypass, useViewport, writeBypass } from './lib/viewport'
import Landing from './routes/Landing'
import Login from './routes/Login'

// 控制台与管理页各自分块：普通用户不会下载管理页的代码
const Console = lazy(() => import('./routes/Console'))
const Admin = lazy(() => import('./routes/Admin'))

export default function App() {
  const { width, narrow } = useViewport()
  const [bypass, setBypass] = useState(readBypass)

  // 窄屏且用户没有坚持要看：整个页面都不挂载，避免遮罩下的动画继续空转
  if (narrow && !bypass) {
    return (
      <ErrorBoundary>
        <DesktopGate
          width={width}
          onContinue={() => {
            writeBypass(true)
            setBypass(true)
          }}
        />
      </ErrorBoundary>
    )
  }

  return (
    <ErrorBoundary>
      <SessionProvider>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/login" element={<Login />} />
          <Route
            path="/chat"
            element={
              <RequireAuth member>
                <Suspense fallback={<div style={{ minHeight: '100vh' }} />}>
                  <Console />
                </Suspense>
              </RequireAuth>
            }
          />
          <Route
            path="/admin"
            element={
              <RequireAuth admin>
                <Suspense fallback={<div style={{ minHeight: '100vh' }} />}>
                  <Admin />
                </Suspense>
              </RequireAuth>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </SessionProvider>
    </ErrorBoundary>
  )
}
