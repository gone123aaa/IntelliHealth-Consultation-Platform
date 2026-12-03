/**
 * 桌面端门槛的判据与存储。
 *
 * 判据只有一个：**CSS 像素宽度**。注意它是 CSS 像素，不是屏幕物理像素——
 * Windows 125%/150% 缩放或浏览器 Ctrl+ 放大都会让 1920 的屏幕落到 1280 以下。
 * 所以这里既提供"当前宽度"给界面显示，也提供"用户坚持要看"的逃生口。
 */

import { useEffect, useState } from 'react'

/**
 * 三栏并排所需的最小宽度。
 *
 * 这个数字不是拍脑袋的：`Console.module.css` 的紧凑档是 220 + 600 + 280 = 1100，
 * 实测 1100 不溢出。改这里的值必须同步改那里，否则会出现"放行了却横向滚动"。
 */
export const MIN_DESKTOP_WIDTH = 1100

const BYPASS_KEY = 'xinglin:gate-bypass'

/** 读取"用户已选择继续"的标记。 */
export function readBypass(): boolean {
  try {
    return window.localStorage.getItem(BYPASS_KEY) === '1'
  } catch {
    // 隐私模式下 localStorage 可能抛异常，按未选择处理
    return false
  }
}

/** 写入/清除"用户已选择继续"的标记。 */
export function writeBypass(on: boolean): void {
  try {
    if (on) window.localStorage.setItem(BYPASS_KEY, '1')
    else window.localStorage.removeItem(BYPASS_KEY)
  } catch {
    // 写不进去也不影响本次会话（App 里另有内存状态）
  }
}

/**
 * 跟踪当前视口宽度。
 *
 * 只监听 resize：浏览器缩放同样会触发 resize，因此不必再叠一个 matchMedia，
 * 免得两套判据在临界值上打架。宽度换算用 requestAnimationFrame 合并，避免连续拖动时刷爆渲染。
 */
export function useViewport(): { width: number; narrow: boolean } {
  const [width, setWidth] = useState(() => window.innerWidth)

  useEffect(() => {
    let frame = 0
    const onResize = () => {
      window.cancelAnimationFrame(frame)
      frame = window.requestAnimationFrame(() => setWidth(window.innerWidth))
    }
    window.addEventListener('resize', onResize)
    return () => {
      window.cancelAnimationFrame(frame)
      window.removeEventListener('resize', onResize)
    }
  }, [])

  return { width, narrow: width < MIN_DESKTOP_WIDTH }
}
