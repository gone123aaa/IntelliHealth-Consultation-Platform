"""抓取 Noto Serif SC / Noto Sans SC 的 woff2 分片到前端本地。

背景：中文 Web 字体被 Google Fonts 切成上百个 unicode-range 分片，
浏览器只会下载**页面实际用到的字符**所在的分片。因此这里做两件事：
1. 把用到的字重的全部分片下载到 `frontend/src/assets/fonts/`；
2. 生成 `frontend/src/styles/fonts.css`，把 URL 指向本地文件。

用法：
    python scripts/fetch_fonts.py
    python scripts/fetch_fonts.py --weights 400,500 --dry-run

失败时不会破坏现有 fonts.css（先写临时文件再替换）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "frontend" / "src" / "assets" / "fonts"
CSS_PATH = ROOT / "frontend" / "src" / "styles" / "fonts.css"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# (CSS 里的 family 名, 本地文件名前缀, Google 查询名)
FAMILIES = {
    "Noto+Serif+SC": ("Noto Serif SC", "serif"),
    "Noto+Sans+SC": ("Noto Sans SC", "sans"),
}

# 只保留实际用到的字重：衬线仅 600（全部标题统一 600），无衬线仅 400。
# 每多一个字重就多 101 个 unicode-range 分片，直接体现在首屏 CSS 体积上。
DEFAULT_WEIGHTS = {"Noto+Serif+SC": ["600"], "Noto+Sans+SC": ["400"]}

BLOCK = re.compile(r"@font-face\s*\{(?P<body>[^}]*)\}", re.DOTALL)
URL = re.compile(r"url\((https://[^)]+\.woff2)\)")
RANGE = re.compile(r"unicode-range:\s*(?P<range>[^;]+);")
WEIGHT = re.compile(r"font-weight:\s*(?P<weight>\d+)")


def fetch(url: str, binary: bool = False):
    """发起一次 GET。

    Args:
        url: 目标地址。
        binary: 是否返回字节。

    Returns:
        文本或字节。

    Raises:
        urllib.error.URLError: 网络失败。
    """
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read()
    return payload if binary else payload.decode("utf-8")


def css_url(family: str, weight: str) -> str:
    """拼出 Google Fonts 的 CSS 地址。

    Args:
        family: 形如 `Noto+Serif+SC`。
        weight: 字重字符串。

    Returns:
        CSS API 地址。
    """
    return (
        f"https://fonts.googleapis.com/css2?family={family}:wght@{weight}"
        "&display=swap&subset=chinese-simplified"
    )


def main() -> int:
    """脚本入口。

    Returns:
        进程退出码。
    """
    parser = argparse.ArgumentParser(description="抓取 Noto SC 字体分片")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不下载")
    args = parser.parse_args()

    FONT_DIR.mkdir(parents=True, exist_ok=True)
    faces: list[str] = []
    total = 0
    downloaded = 0

    for family, weights in DEFAULT_WEIGHTS.items():
        display, slug = FAMILIES[family]
        for weight in weights:
            url = css_url(family, weight)
            print(f"[css] {display} {weight}")
            try:
                css = fetch(url)
            except Exception as exc:  # 网络失败要明确告知，不静默跳过
                print(f"  失败：{exc}", file=sys.stderr)
                return 1

            blocks = BLOCK.findall(css.replace("src:", "src:"))
            for index, body in enumerate(BLOCK.finditer(css)):
                chunk = body.group("body")
                match_url = URL.search(chunk)
                match_range = RANGE.search(chunk)
                match_weight = WEIGHT.search(chunk)
                if not match_url or not match_range:
                    continue
                filename = f"{slug}-{weight}-{index:03d}.woff2"
                target = FONT_DIR / filename
                total += 1
                if not args.dry_run and not target.exists():
                    try:
                        blob = fetch(match_url.group(1), binary=True)
                        target.write_bytes(blob)
                        downloaded += 1
                    except Exception as exc:
                        print(f"  分片下载失败 {filename}: {exc}", file=sys.stderr)
                        continue
                local_weight = match_weight.group("weight") if match_weight else weight
                faces.append(
                    "@font-face {\n"
                    f"  font-family: '{display}';\n"
                    "  font-style: normal;\n"
                    f"  font-weight: {local_weight};\n"
                    "  font-display: swap;\n"
                    f"  src: url('../assets/fonts/{filename}') format('woff2');\n"
                    f"  unicode-range: {match_range.group('range').strip()};\n"
                    "}"
                )
            print(f"  分片 {len(blocks)} 个")

    if args.dry_run:
        print(f"计划：{total} 个分片（dry-run，未写入）")
        return 0

    header = (
        "/* 由 scripts/fetch_fonts.py 生成，请勿手改。\n"
        f"   {len(faces)} 个 unicode-range 分片；浏览器只下载实际用到的字符所在分片。 */\n\n"
    )
    temp = CSS_PATH.with_suffix(".css.tmp")
    temp.write_text(header + "\n\n".join(faces) + "\n", encoding="utf-8")
    temp.replace(CSS_PATH)
    print(
        json.dumps(
            {"faces": len(faces), "new_downloads": downloaded, "dir": str(FONT_DIR)},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
