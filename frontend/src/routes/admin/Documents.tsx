/** 文献：上传暂存区（只落盘、不入库）。 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, adminDocuments, deleteDocument, uploadDocument } from '../../lib/api'
import type { DocumentItem } from '../../lib/types'
import styles from '../Admin.module.css'
import { clock, fileSize } from './shared'

export default function Documents() {
  const [items, setItems] = useState<DocumentItem[]>([])
  const [directory, setDirectory] = useState('')
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const load = useCallback(async () => {
    try {
      const value = await adminDocuments()
      setItems(value.items)
      setDirectory(value.directory)
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '上传目录读取失败')
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  async function onPick(file: File | null) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setNotice('只接受 PDF：入库脚本只扫 *.pdf，收别的格式等于收一个永远不会被处理的东西。')
      return
    }
    setBusy(true)
    setNotice(null)
    try {
      const value = await uploadDocument(file)
      setItems(value.items)
      setNotice(
        value.duplicate
          ? `这份内容已经在暂存区里了：${value.name}（按内容哈希判重，不会存两份）`
          : `已上传：${value.name}`,
      )
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '上传失败')
    } finally {
      setBusy(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  async function remove(item: DocumentItem) {
    if (!window.confirm(`删除「${item.name}」？文件会从上传目录移除，不可恢复。`)) return
    setNotice(null)
    try {
      const value = await deleteDocument(item.name)
      setItems(value.items)
      setNotice(`已删除：${item.name}`)
    } catch (error) {
      setNotice(error instanceof ApiError ? error.message : '删除失败')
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
          <h2>上传文献</h2>
          <span className={styles.headActions}>
            <button type="button" className={styles.ghost} onClick={() => void load()}>
              刷新
            </button>
            <button
              type="button"
              className={styles.primary}
              onClick={() => inputRef.current?.click()}
              disabled={busy}
            >
              {busy ? '上传中…' : '选择 PDF'}
            </button>
          </span>
        </div>

        <p className={styles.hintBlock}>
          文件只落到 <code className={styles.code}>{directory || 'data/uploads'}</code>，不会进入语料库，也不会触发入库；
          按内容哈希去重，同一份文件换个名字再传也不会存两份。
        </p>

        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          hidden
          onChange={(event) => void onPick(event.target.files?.[0] ?? null)}
        />

        <p className={styles.muted}>
          入库仍需运维在停服后跑 <code className={styles.code}>python -m contexts.medical_qa.cli ingest</code>：
          Milvus Lite 单进程独占，服务在跑的时候脚本会撞锁。
        </p>
      </section>

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>暂存区（{items.length}）</h2>
          <span className={styles.muted}>删除只动暂存区，不影响已入库内容</span>
        </div>

        {items.length === 0 ? (
          <p className={styles.muted}>还没有上传任何文件。</p>
        ) : (
          <ul className={styles.docList}>
            {items.map((item) => (
              <li key={item.name} className={styles.docRow}>
                <span className={styles.docName}>{item.name}</span>
                <span className={`${styles.docMeta} tnum`}>
                  {fileSize(item.size)} · {clock(item.modified_at)} · {item.sha256.slice(0, 8)}
                </span>
                <button type="button" className={styles.docDelete} onClick={() => void remove(item)} aria-label={`删除 ${item.name}`}>
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  )
}
