"""一次性脚本：给所有使用 --font-serif 的规则补上 font-weight: 600。

背景：此前只加载了 Noto Serif SC 的 600 字重，未显式声明权重的规则会静默回退到
系统衬线体（宋体/SimSun），导致同一页出现两种衬线字形。补齐后只保留 600 一种字重。

用法：python scripts/normalize_serif_weight.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "frontend" / "src"
PATTERN = re.compile(r"^(?P<indent>\s*)font-family:\s*var\(--font-serif\);\s*$")


def process(path: Path) -> bool:
    """给单个文件补齐衬线字重。

    Args:
        path: CSS 文件路径。

    Returns:
        True 表示有改动。
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    changed = False
    for index, line in enumerate(lines):
        out.append(line)
        match = PATTERN.match(line)
        if not match:
            continue
        # 看这条规则后续几行有没有 font-weight（直到 } 为止）
        lookahead = lines[index + 1 : index + 4]
        block = " ".join(lookahead)
        if "font-weight" in block.split("}", 1)[0]:
            continue
        out.append(f"{match.group('indent')}font-weight: 600;")
        changed = True
    if changed:
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return changed


def main() -> int:
    """遍历样式文件并报告改动。

    Returns:
        进程退出码。
    """
    touched = 0
    for path in sorted(ROOT.rglob("*.css")):
        if path.name == "fonts.css":
            continue
        if process(path):
            touched += 1
            print(f"updated {path.relative_to(ROOT)}")
    print(f"files touched: {touched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
