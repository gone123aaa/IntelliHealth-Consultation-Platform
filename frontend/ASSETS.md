# 素材与许可

> 本文件记录前端用到的每一样「非代码资产」：来源、许可、获取方式。
> 规则：**没有记录来源的素材不允许进仓库**。占位素材必须显式标注"占位"。

## 影像（v5，2026-12-03）

静帧来自 **Pexels**，遵循 [Pexels License](https://www.pexels.com/license/)：可免费用于商业与非商业项目、无需署名、不得转售原素材、不得暗示作者背书。

首屏视频来自 **Mixkit**，遵循 [Mixkit Free License](https://mixkit.co/license/)：可免费用于商业与非商业项目、无需署名、不得把素材本身作为素材转售。

| 用途 | 文件 | 作者 | 来源 | 处理 |
| --- | --- | --- | --- | --- |
| 首屏背景视频 | `public/media/hero.mp4` | Mixkit | [mixkit.co](https://mixkit.co/free-stock-video/) 素材 #18797（书架） | 1280×720 版本，4.37 MB，静音循环，`preload=metadata` |
| 首屏 poster | `public/media/hero-poster.webp` | 同上 | 同上（`18797-thumb-720-0.jpg`） | 1280×720 → WebP q70，63 KB |
| 服务磁贴 1 · 咨询辅助 | `public/media/scene-consult.webp` | kaboompics.com | [pexels.com/photo/7195310](https://www.pexels.com/photo/7195310/) | 1400×934，38 KB |
| 服务磁贴 2 · 知识底座 | `public/media/scene-herbs.webp` | Chinese Medicine Podcast | [pexels.com/photo/12809571](https://www.pexels.com/photo/12809571/) | 1400×933，124 KB |
| 服务磁贴 3 · 流程支持 | `public/media/scene-tea.webp` | Anna Pou | [pexels.com/photo/8330255](https://www.pexels.com/photo/8330255/) | 1200×1800，182 KB |
| 登录页左栏画面 | 复用 `scene-herbs.webp` | 同上 | 同上 | 同一文件，`object-position: 62% 46%` 换一个取景位置，避免与首页磁贴"复制粘贴" |

**视频为什么换掉森林**：v3 用森林光斑，压一层接近底色的白纱后只剩"呼吸感"，但画面没有信息，整块首屏看起来像一张有噪点的白纸。v5 把首屏改成**深色分带**（参考 Apple 的分带节奏），视频不再被遮，而是要经得起看。

**为什么最后是书架，不是"翻开的书"**：先试了干茶叶特写（#20824）——质感好，但与下方"药材 / 倒茶"两张静帧语义重复，"草本"在页面上出现了三次。又试了手翻书页（#1724）——书页是白的，白字压上去要么加厚纱幕（回到 v3 的毛病），要么换深色文字；都不对。最后选**书架**（#18797）：暗部多、色温偏暖褐、语义直接是"文献"，白字压得住，也让"依据"这条线第一次有了自己的画面。

**poster 为什么值得加**：视频 4.37 MB，首帧解码前有一段空窗。poster 是同一帧的 WebP（63 KB），在 `preload=metadata` 时先顶上来，避免"白块闪一下"。

**生成方式**：

- 封面：`python scripts/prepare_media.py`（需要 Pillow；把 `var/assets-probe/{pexels_id}.jpg` 转 WebP 并压到 ≤300 KB）
- 视频（Mixkit）：`https://assets.mixkit.co/videos/{id}/{id}-720.mp4`；1080 版本可能返回 403，720 稳定。
- 视频（Pexels 旧路径）：`https://videos.pexels.com/video-files/{id}/{id}-sd_960_540_30fps.mp4`；`/download/video/{id}/` 是最高清晰度（约 9 MB），超预算。

**替换约定**：换成自制或其它来源时，必须更新本表并保留同等信息量（作者/来源/许可/处理方式）。

## 字体

| 项 | 值 |
| --- | --- |
| 家族 | Noto Sans SC（正文、标题、数字） |
| 字重 | 400（v3 起不再使用 Serif；Serif 分片仍在仓库里，但页面不引用就不会下载） |
| 来源 | Google Fonts CSS API（`fonts.googleapis.com/css2?family=...`） |
| 许可 | SIL Open Font License 1.1 |
| 落地位置 | `src/assets/fonts/*.woff2`（unicode-range 分片） |
| 生成脚本 | `python scripts/fetch_fonts.py`（可重复执行，已存在的分片会跳过） |
| 生成的样式 | `src/styles/fonts.css`（每条 `@font-face` 带 `unicode-range` 与 `font-display: swap`） |

**为什么分片**：中文 Web 字体被切成按字频划分的分片，浏览器**只下载页面实际用到的字符**所在分片。
所以首屏真实字体请求通常是个位数，不是全部文件。

**回退策略**：未抓取字体或分片缺失时，`tokens.css` 的 `--font-sans` 会退到系统中文黑体，界面仍可用。

## 图标

| 项 | 说明 |
| --- | --- |
| `public/favicon.svg` | 自行绘制（墨底 + 杏色印框 + 「问」的简写笔画），无第三方来源 |
| 优势区四个图标 | 内联 SVG 手写路径（26×26，1.5px 描边），无第三方图标库 |

## 已知缺口

- 视频只有 540p 单档，没有多清晰度自适应；桌面端固定 ≥1100px，可接受。
- 首页不做移动端适配（产品决定），手机访客看到的是「请把窗口放宽到 1100px 以上」。
