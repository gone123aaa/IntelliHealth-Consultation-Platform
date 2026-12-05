/** 概览：运行状态（浅检 / 深检）。 */

import { useCallback, useEffect, useState } from 'react'
import { ApiError, adminHealth, adminHealthDeep } from '../../lib/api'
import type { HealthResponse } from '../../lib/types'
import styles from '../Admin.module.css'
import { COMPONENT_LABELS, COMPONENT_ORDER } from './shared'

export default function Overview() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthDeep, setHealthDeep] = useState(false)
  const [healthAt, setHealthAt] = useState<string | null>(null)
  const [checking, setChecking] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  const loadHealth = useCallback(async (deep = false) => {
    setChecking(true)
    setNotice(null)
    try {
      const value = deep ? await adminHealthDeep() : await adminHealth()
      setHealth(value)
      setHealthDeep(deep)
      setHealthAt(new Date().toLocaleTimeString('zh-CN', { hour12: false }))
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '运行状态读取失败')
    } finally {
      setChecking(false)
    }
  }, [])

  useEffect(() => {
    void loadHealth()
  }, [loadHealth])

  const components = health
    ? Object.entries(health.components).sort(
        ([a], [b]) => COMPONENT_ORDER.indexOf(a) - COMPONENT_ORDER.indexOf(b),
      )
    : []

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
          <h2>运行状态</h2>
          <span className={styles.headActions}>
            <button type="button" className={styles.ghost} onClick={() => void loadHealth(false)} disabled={checking}>
              刷新
            </button>
            <button type="button" className={styles.primary} onClick={() => void loadHealth(true)} disabled={checking}>
              {checking ? '检测中…' : '深度检测'}
            </button>
          </span>
        </div>

        <p className={styles.hintBlock}>
          刷新只确认「产物在不在」，一秒内返回；深度检测会真的连一次向量库、加载一次 BM25 索引、编码一次文本、调一次生成模型，通常要十几秒。
        </p>

        {health ? (
          <>
            <p className={styles.summary} data-state={health.status}>
              {healthDeep
                ? health.status === 'ok'
                  ? '深度检测通过：依赖都能真的调起来'
                  : '深度检测发现问题，见下表'
                : health.status === 'ok'
                  ? '浅检通过：产物齐全，未验证可调用'
                  : '有依赖缺失或不可用'}
              {healthAt && <span className={styles.stamp}> · {healthAt}</span>}
            </p>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>组件</th>
                  <th>状态</th>
                  <th>说明</th>
                  <th className={styles.num}>耗时</th>
                </tr>
              </thead>
              <tbody>
                {components.map(([name, item]) => (
                  <tr key={name}>
                    <td>{COMPONENT_LABELS[name] ?? name}</td>
                    <td>
                      <span className={styles.dot} data-ok={item.ok} />
                      {item.ok ? '可用' : '不可用'}
                    </td>
                    <td className={styles.muted}>{item.detail ?? '—'}</td>
                    <td className={`${styles.num} tnum`}>{item.elapsed_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <p className={styles.muted}>读取中…</p>
        )}
      </section>
    </>
  )
}
