import styles from './DesktopGate.module.css'

type Props = {
  /** 当前 CSS 像素宽度，直接展示给用户——被挡住的人最想知道的就是"差多少"。 */
  width: number
  /** 用户选择"仍然继续"后的回调。 */
  onContinue: () => void
}

/**
 * 窄屏提示。
 *
 * 这里是**替换**整页内容，而不是盖一层遮罩：遮罩下面继续跑视频和解码动画，
 * 键盘还能 Tab 进看不见的链接，等于让被挡住的人为看不见的页面付费。
 */
export default function DesktopGate({ width, onContinue }: Props) {
  return (
    <div className={styles.gate} role="dialog" aria-modal="true" aria-labelledby="gate-title">
      <p className={styles.title} id="gate-title">
        请把窗口放宽到 1100px 以上
      </p>
      <p className={styles.hint}>
        当前窗口宽 <b className="tnum">{width}px</b>
        。这个界面是三栏并排阅读：左侧历史、中间问答、右侧依据。
      </p>
      <p className={styles.hint}>
        常见原因是系统缩放或浏览器放大。按 <kbd>Ctrl</kbd> + <kbd>0</kbd> 恢复 100%，或直接最大化窗口。
      </p>
      <button type="button" className={styles.continue} onClick={onContinue}>
        仍然继续（布局会变挤）
      </button>
    </div>
  )
}
