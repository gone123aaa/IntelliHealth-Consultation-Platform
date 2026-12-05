/** 配置：白名单内的参数可在线修改，其余只读。 */

import { useCallback, useEffect, useState } from 'react'
import { ApiError, adminConfig, patchConfig } from '../../lib/api'
import type { ConfigItem } from '../../lib/types'
import styles from '../Admin.module.css'
import { CONFIG_HINTS } from './shared'

export default function Settings() {
  const [config, setConfig] = useState<ConfigItem[]>([])
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [savingKey, setSavingKey] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      const value = await adminConfig()
      setConfig(value.items)
      setDraft(Object.fromEntries(value.items.map((item) => [item.key, item.value])))
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '配置读取失败')
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  async function save(key: string) {
    setSavingKey(key)
    setNotice(null)
    try {
      const value = await patchConfig(key, (draft[key] ?? '').trim())
      setConfig(value.items)
      setDraft(Object.fromEntries(value.items.map((item) => [item.key, item.value])))
      setNotice(`已更新 ${key}，下一个请求生效`)
    } catch (caught) {
      setNotice(caught instanceof ApiError ? caught.message : '保存失败')
    } finally {
      setSavingKey(null)
    }
  }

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
          <h2>运行配置</h2>
          <span className={styles.muted}>只有标注「可改」的项支持在线修改</span>
        </div>
        <table className={styles.table}>
          <thead>
            <tr>
              <th>配置项</th>
              <th>当前值</th>
              <th>来源</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody>
            {config.map((item) => (
              <tr key={item.key}>
                <td>
                  <code className={styles.code}>{item.key}</code>
                </td>
                <td>
                  {item.editable ? (
                    <span className={styles.editRow}>
                      <input
                        className={styles.input}
                        value={draft[item.key] ?? ''}
                        onChange={(event) =>
                          setDraft((prev) => ({ ...prev, [item.key]: event.target.value }))
                        }
                      />
                      <button
                        type="button"
                        className={styles.ghost}
                        onClick={() => void save(item.key)}
                        disabled={savingKey === item.key || (draft[item.key] ?? '') === item.value}
                      >
                        {savingKey === item.key ? '保存中' : '保存'}
                      </button>
                    </span>
                  ) : (
                    <span className="tnum">{item.value}</span>
                  )}
                </td>
                <td className={styles.muted}>{item.source === 'override' ? '在线修改' : '配置文件'}</td>
                <td className={styles.muted}>{CONFIG_HINTS[item.key] ?? '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  )
}
