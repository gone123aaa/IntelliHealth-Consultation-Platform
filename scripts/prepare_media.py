"""把下载的候选静帧转成 WebP（≤300KB），输出到 frontend/public/media。

用法：
    python scripts/prepare_media.py
需要 Pillow；路径相对仓库根。

素材候选放在 `var/assets-probe/{pexels_photo_id}.jpg`，来源与许可见 `frontend/ASSETS.md`。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "var" / "assets-probe"
OUT = ROOT / "frontend" / "public" / "media"

JOBS = {
    "7195310": ("scene-consult.webp", 1400),
    "12809571": ("scene-herbs.webp", 1400),
    "8330255": ("scene-tea.webp", 1200),
    "6129652": ("scene-team.webp", 1400),
}
LIMIT = 300 * 1024


def main() -> int:
    """批量转换并打印结果。

    Returns:
        进程退出码。
    """
    OUT.mkdir(parents=True, exist_ok=True)
    for photo_id, (name, width) in JOBS.items():
        source = SRC / f"{photo_id}.jpg"
        if not source.is_file():
            print(f"skip {name}: {source} missing")
            continue
        image = Image.open(source).convert("RGB")
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        quality = 82
        for quality in (82, 74, 66, 58, 50):
            target = OUT / name
            image.save(target, "WEBP", quality=quality, method=6)
            size = target.stat().st_size
            if size <= LIMIT:
                break
        print(f"{name:22s} {image.width}x{image.height} q={quality} {size / 1024:.0f}KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
