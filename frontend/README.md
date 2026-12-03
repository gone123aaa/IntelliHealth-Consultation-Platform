# 前端（F0 已完成）

大健康 AI 智能问述平台的前端。设计依据：[`docs/05_前端设计方案.md`](../docs/05_前端设计方案.md)。

## 运行

```powershell
cd D:\code\test\frontend
npm install          # 首次
npm run dev          # http://localhost:5173
```

**必须先起后端**（前端没有 mock 服务器，接口走 Vite 代理）：

```powershell
cd D:\code\test
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

其他命令：

```powershell
npm run build        # tsc --noEmit + vite build（产物在 dist/）
npm run typecheck    # 只做类型检查
```

## 接口与代理

后端**没有 CORS 中间件**，所以前端只走同源代理，不直连 `127.0.0.1:8000`：

| 前缀 | 转发到 |
| --- | --- |
| `/v1/*` | `http://127.0.0.1:8000` |
| `/health` | `http://127.0.0.1:8000` |

`VITE_API_BASE` 仅用于生产反向代理场景，默认留空。

> Vite 默认绑定 `::1`，用 `http://localhost:5173` 访问；`127.0.0.1` 可能连不上。

## 目录

```
src/
├─ App.tsx                   路由（Landing 同步、Console 懒加载）
├─ components/
│  ├─ DesktopGate.tsx        <1280px 的提示层
│  ├─ ErrorBoundary.tsx      渲染崩溃兜底
│  └─ *.module.css
├─ routes/
│  ├─ Landing.tsx            首屏 + 三幕（F1/F2 补画面与动效）
│  └─ Console.tsx            控制台：三模式独立会话、参考问题栏、证据分组、历史
├─ lib/
│  ├─ api.ts                 请求封装（超时/取消/错误分层）
│  ├─ history.ts             localStorage 最近 20 条
│  ├─ mock.ts                仅网络失败时使用的演示样例
│  └─ types.ts               与后端 schema 对齐的类型 + 枚举标签
└─ styles/
   ├─ tokens.css             设计令牌（颜色/字体/间距/动效）
   ├─ fonts.css              由 scripts/fetch_fonts.py 生成
   └─ global.css             重置、焦点、reduced-motion、桌面门禁
```

## 已实现（F0）

- 工程可跑、可构建、类型严格（`noUnusedLocals` 开启）。
- 设计令牌与设计文档一一对应。
- 字体本地化：303 个 unicode-range 分片，见 [`ASSETS.md`](./ASSETS.md)。
- 代理打通后端：`/health` 与 `/v1/chat` 实测通过（真实 answer / route / evidence）。
- 控制台可用：四种模式（文献 / 图谱 / 双路 / 工具）、URL 同步、**一个会话锁定一种检索方式**、请求按模式取消与竞态丢弃、参考问题常驻（8 组，按模式分「能答 / 查不到」两段，标注由 `scripts/probe_prompts.py` 体检得出）、证据按 `stage` 分组、历史记录（左栏会话，可清空）。
- 管理页可用：浅检 / 深度检测、语料重建进度与上次构建、问答记录（待改进筛选 / 标记 / 清空）、运行配置、异常日志（请求号）。

## 还没做

- Landing 的三幕画面与滚动动效（F1/F2）。
- 影像素材（视频 + 3 张静帧）仍是 CSS 占位，清单见 `ASSETS.md`。
- `[n]` 点击联动、逐句落定动画、无障碍细节打磨（F3/F4）。
- 首屏 CSS 体积（字体 face 约 290 KB）尚未压缩。
