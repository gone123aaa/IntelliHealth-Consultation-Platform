import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 后端没有 CORS 中间件，浏览器只能走同源代理；不要直连 127.0.0.1:8000。
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    // 编辑器原子写入会先生成 .*.tmpdir/*.tmp 再改名；Windows 上 watcher 盯到它会被 EBUSY 打挂。
    // public/media 是静态大文件，同样不需要热更新，写入过程中被 watch 也会炸。
    watch: { ignored: ['**/.*.tmpdir/**', '**/public/media/**'] },
    proxy: {
      '/v1': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/health': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
  build: {
    target: 'es2020',
    chunkSizeWarningLimit: 400,
  },
})
