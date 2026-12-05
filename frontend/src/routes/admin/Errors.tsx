/** 异常日志：系统故障与内容拦截分开看。 */

import { useCallback, useEffect, useState } from 'react'
import { ApiError, adminErrors } from '../../lib/api'
import type { ErrorEvent } from '../../lib/types'
import styles from '../Admin.module.css'
import { clock } from './shared'

const LEVELS: Array<{ value: '' | 'error' | 'warning'; label: string }> = [
  { value: '', label: '全部' },
  { value: 'error', label: '错误' },
  { value: 'warning', label: '警告' },
]

export default function Errors() {
  const [errors, setErrors] = useState<ErrorEvent[]>([])
  const [level, setLevel] = useState<'' | 'error' | 'warning'>('')
  const [notice, setNotice] = useState<string | null>(null)

  const load = useCallback(async (nextLevel: string) => {
    try {
      const value = await adminErrors(50, nextLevel || undefined)
      setErrors(value.items)
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '异常日志读取失败')
    }
  }, [])

  useEffect(() => {
    void load('')
  }, [load])

  return (
    <>
      {notice && (
        <p className={styles.notice} role="status">
          {notice}
          <button type="button" className={styles.dismiss} onClick={() => setNotice(null)} aria-label="关闭提示">
            ×
          </button>
        </p>
      )}

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>异常日志</h2>
          <span className={styles.filters}>
            {LEVELS.map((item) => (
              <button
                key={item.value || 'all'}
                type="button"
                className={styles.chip}
                data-active={level === item.value}
                onClick={() => {
                  setLevel(item.value)
                  void load(item.value)
                }}
              >
                {item.label}
              </button>
            ))}
            <button type="button" className={styles.ghost} onClick={() => void load(level)}>
              刷新
            </button>
          </span>
        </div>

        <p className={styles.hintBlock}>
          <strong>错误</strong>是系统故障（模型超时、依赖连不上、内部异常）；
          <strong>警告</strong>是内容被拦（护栏判定无依据、提示词注入被拒）。
          只保存路径、错误码与异常类名，不保存用户问题原文。
        </p>

        {errors.length === 0 ? (
          <p className={styles.muted}>暂无记录。</p>
        ) : (
          <table className={styles.table}>
            <thead>
              <tr>
                <th>时间</th>
                <th>级别</th>
                <th>错误码</th>
                <th>路径</th>
                <th>请求号</th>
                <th>说明</th>
                <th className={styles.num}>耗时</th>
              </tr>
            </thead>
            <tbody>
              {errors.map((item) => (
                <tr key={item.id}>
                  <td className={`${styles.muted} tnum`}>{clock(item.ts)}</td>
                  <td>
                    <span className={styles.levelTag} data-level={item.level}>
                      {item.level === 'warning' ? '警告' : '错误'}
                    </span>
                  </td>
                  <td>
                    <code className={styles.code}>{item.code}</code>
                  </td>
                  <td className={styles.muted}>{item.path ?? '—'}</td>
                  <td className={`${styles.muted} tnum`}>{item.request_id ?? '—'}</td>
                  <td className={styles.detailCell}>
                    {item.message}
                    {item.detail && <span className={styles.detailExtra}>{item.detail}</span>}
                  </td>
                  <td className={`${styles.num} tnum`}>{item.elapsed_ms} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  )
}
