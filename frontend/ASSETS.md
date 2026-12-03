# 素材与许可

> 本文件记录前端用到的每一样「非代码资产」：来源、许可、获取方式。
> 规则：**没有记录来源的素材不允许进仓库**。占位素材必须显式标注"占位"。

## 影像（v7，2026-12-03）

静帧来自 **Pexels**，遵循 [Pexels License](https://www.pexels.com/license/)：可免费用于商业与非商业项目、无需署名、不得转售原素材、不得暗示作者背书。

首屏视频来自 **Mixkit**，遵循 [Mixkit Free License](https://mixkit.co/license/)：可免费用于商业与非商业项目、无需署名、不得把素材本身作为素材转售。

| 用途 | 文件 | 作者 | 来源 | 处理 |
| --- | --- | --- | --- | --- |
| 首屏背景视频 | `public/media/hero.mp4` | Mixkit | [mixkit.co](https://mixkit.co/free-stock-video/woman-runs-freely-among-tea-plantations-at-sunset-49322/) 素材 #49322（茶园航拍） | 1280×720 版本，4.12 MB，静音循环，`preload=metadata` |
| 首屏 poster | `public/media/hero-poster.webp` | 同上 | 同上（`49322-thumb-720-0.jpg`） | 1280×720 → 套上 CSS 滤镜 → 1024×576 WebP q62，139 KB |
| 服务磁贴 1 · 咨询辅助 | `public/media/scene-consult.webp` | kaboompics.com | [pexels.com/photo/7195310](https://www.pexels.com/photo/7195310/) | 1400×934，38 KB |
| 服务磁贴 2 · 知识底座 | `public/media/scene-herbs.webp` | Chinese Medicine Podcast | [pexels.com/photo/12809571](https://www.pexels.com/photo/12809571/) | 1400×933，124 KB |
| 服务磁贴 3 · 流程支持 | `public/media/scene-tea.webp` | Anna Pou | [pexels.com/photo/8330255](https://www.pexels.com/photo/8330255/) | 1200×1800，182 KB |
| 登录页全屏底图 | `public/media/login-tea.webp` | Hồng Quang Official | [pexels.com/photo/33428114](https://www.pexels.com/photo/33428114/)（越南茶园，逆光嫩叶） | 2400×1600 源 → 16:9 居中裁切 → 1920×1080 WebP q72，89 KB |

**登录页为什么换图（v7）**：v5/v6 复用 `scene-herbs` 做左半个画面，改成「全屏图 + 居中玻璃卡」之后，
一张暗木桌铺满 1440×900 会显得像药铺的宣传页，而且和首屏那条明亮茶园不是同一个气质。
换成 #33428114（逆光下的嫩叶）之后，画面亮、有光斑、留白足够让居中的卡压得住；
它是横构图，但主体在中间，裁成 16:9 不丢东西。

**为什么从书架换成茶园**：v5 的书架（#18797）解决的是"语义"，没解决"亮度"——它暗到必须靠 0.58 的纱幕和 `brightness(0.88)`
才压得住字，画面本身只剩书脊的轮廓；随后把亮度拉到 1.06、纱幕降到 0.48，书脊红了绿了，但整块首屏仍在"夜里"。
这一轮换了评判标准：**首屏要亮，且亮着还能读**。按这个标准在 Mixkit 里按亮度筛（见下），最后是茶园航拍（#49322）：
天光均匀、没有高光死白、茶垄的弧线给画面结构，而且它把"草本 / 养生"这条线讲在大尺度上——和下方两张"药材 / 倒茶"的静物
**不是重复**，是远近各一次。

**怎么筛的**：`mixkit.co` 的 tea / herb / light / drink / wellness / food / relaxing-nature / bamboo / medicine / spa
十个分类页抓 id，共 220 条；按 slug 关键词收窄到 79 条，拉 360px 缩略图算平均亮度排序，取最亮的 20 张拼成联络表看语义，
选出 6 条下载 720p 原片，再用**真组件**搭一个对比页（真滤镜 + 真纱幕 + 真 68px 衬线，50% 等比缩放）逐条截图。

**为什么不要另外五条**：茶叶特写与下方静帧撞语义；剪影喝茶（#25377）有"人"但比书架还暗；竹影灰墙（#20348）留白最舒服
但偏冷、不是"晨光"这一族；晨光竹叶（#20715）信息量最少；手拨茶叶（#20823）白瓷正压在副标上，18px 那行最吃力。

**poster 为什么把滤镜烘进去**：视频套着 `saturate(.95) hue-rotate(-8) brightness(1.06)` 在播，poster 若是原帧，
视频起播那一瞬颜色会"跳"一下。所以 poster 先用同样的公式（HSV 移色相 + 往灰度收 5% + 乘 1.06）处理再压 WebP。
139 KB 比 v5 的 63 KB 大，原因是这张画面全是细田垄，高频细节压不下去；首屏视频本来就 4.12 MB，poster 这个量级不碍事。

**poster 为什么值得加**：视频 4.12 MB，首帧解码前有一段空窗。poster 是同一帧、已套滤镜的 WebP（139 KB），在 `preload=metadata` 时先顶上来，避免"白块闪一下"。

**生成方式**：

- 封面：`python scripts/prepare_media.py`（需要 Pillow；把 `var/assets-probe/{pexels_id}.jpg` 转 WebP 并压到 ≤300 KB）
- 图片（Pexels CDN 直取，`pexels.com/search/` 会 403 但 CDN 不限）：`https://images.pexels.com/photos/{id}/pexels-photo-{id}.jpeg?auto=compress&cs=tinysrgb&w=2400`；
  登录页那张就是这么取的（2400×1600，323 KB），再用 Pillow 裁成 16:9、压到 WebP。
- 视频（Mixkit）：`https://assets.mixkit.co/videos/{id}/{id}-720.mp4`；1080 版本与 `-thumb-1080-*` 都返回 403，720 稳定。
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
| 优势区四个图标 | 已删除（`WHY` 改成纯文字四条，见 `docs/05` §12.13） |

## 已知缺口

- 视频只有 720p 单档（Mixkit 的 1080 源对本机 403），没有多清晰度自适应；桌面端固定 ≥1100px、内网访问，可接受。
- 首页不做移动端适配（产品决定），手机访客看到的是「请把窗口放宽到 1100px 以上」。
- 素材里的"人"与"场景"都是通用图库，不是本机构实拍；对外宣传前建议换成自有影像。
