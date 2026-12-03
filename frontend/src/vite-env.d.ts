/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** 仅用于反向代理场景覆盖接口前缀；默认留空走同源。 */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
