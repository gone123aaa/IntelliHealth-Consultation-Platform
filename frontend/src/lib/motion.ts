/**
 * 动效相关的环境判断。
 *
 * 首页与流程线现在只用 CSS 动画，不再依赖 GSAP / Lenis；
 * 这里只保留「用户是否要求减少动效」，供少数需要读代码分支的地方使用。
 */

export function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}
