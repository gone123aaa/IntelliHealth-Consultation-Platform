# 素材与许可

> 本文件记录前端用到的每一样「非代码资产」：来源、许可、获取方式。
> 规则：**没有记录来源的素材不允许进仓库**。占位素材必须显式标注"占位"。

## 影像（v3，2026-12-03）

全部来自 **Pexels**，遵循 [Pexels License](https://www.pexels.com/license/)：可免费用于商业与非商业项目、无需署名、不得转售原素材、不得暗示作者背书。

| 用途 | 文件 | 作者 | 来源 | 处理 |
| --- | --- | --- | --- | --- |
| 首屏背景视频 | `public/media/hero.mp4` | Stefanie Jockschat | [pexels.com/video/19063799](https://www.pexels.com/video/19063799/) | 原始 1920×1080 → 取 960×540 版本，2.9 MB，静音循环，`preload=metadata` |
| 服务卡 1 · 健康咨询辅助 | `public/media/scene-consult.webp` | kaboompics.com | [pexels.com/photo/7195310](https://www.pexels.com/photo/7195310/) | 1400×934，38 KB |
| 服务卡 2 · 知识底座与检索 | `public/media/scene-herbs.webp` | Chinese Medicine Podcast | [pexels.com/photo/12809571](https://www.pexels.com/photo/12809571/) | 1400×933，124 KB |
| 服务卡 3 · 咨询流程支持 | `public/media/scene-tea.webp` | Anna Pou | [pexels.com/photo/8330255](https://www.pexels.com/photo/8330255/) | 1200×1800，182 KB |
| 登录页左栏画面 | 复用 `scene-herbs.webp` | 同上 | 同上 | 同一文件，`object-position: 62% 46%` 换一个取景位置，避免与首页卡片"复制粘贴" |

**为什么是这三张**：它们对应咨询的三个时刻——**戴着耳机接咨询**（辅助）、**药材与知识**（底座）、**把茶倒出来**（一次完整交付）。
都是"有人在做事"的画面，没有医疗器械特写，不会对平台能力造成临床暗示。

**登录页为什么用第二张**：试过"倒茶"和"接咨询"两张。倒茶那张冷调偏蓝，和「晨光与呼吸」的暖薄荷打架；
接咨询那张是典型的客服摆拍，还带明显的外籍面孔，像图库样片。药材那张的琥珀与奶白正好落在调色板里，
深色纱幕压到 0.9 之后左下角足够暗，白字压得住。

**视频为什么合适**：森林里阳光穿过树叶的散景。用近底色的白纱幕压过之后只剩一层光斑，
它提供"呼吸感"而不是抢注意力；同时整段没有人物与器械，不会让人误以为这是诊室实录。

**生成方式**：

- 静帧：`python scripts/prepare_media.py`（需要 Pillow；把 `var/assets-probe/{pexels_id}.jpg` 转 WebP 并压到 ≤300 KB）
- 视频：`https://videos.pexels.com/video-files/{id}/{id}-sd_960_540_30fps.mp4`。
  注意 `https://www.pexels.com/download/video/{id}/` 会拿到最高清晰度（约 9 MB），超出预算。
  部分视频的清晰度文件名不是这个模式（试 head 请求会 404），换 ID 或换清晰度即可。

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
