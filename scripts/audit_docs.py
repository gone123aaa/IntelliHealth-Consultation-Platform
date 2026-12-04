"""核对 docs/04（项目逻辑梳理）的函数表：文件是否存在、符号是否还在、行号是否还指着它。

用法：python scripts\audit_docs.py → 打印结论并把明细写到 var/audit_docs04.json。

docs/04 有 319 条定义行，格式形如：
    | `domain/graph/formatter.py:30` | 常量 | `MAX_ITEMS = 15` | 说明 | 调用方 |

人工核不动，所以按符号名回查源码：
- 文件不存在 → missing_file
- 文件里找不到这个符号 → missing_symbol
- 符号出现多次，无法确定行号 → ambiguous（只报不动）
- 行号偏差 > 3 → drift（可自动修，前提是符号唯一）
"""

from __future__ import annotations

import io
import json
import pathlib
import re
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "04_项目逻辑梳理.md"
ROW = re.compile(r"^\|\s*`([^`]+?):(\d+)`\s*\|")
CODE_CELL = re.compile(r"`([^`]+)`")


@dataclass
class Entry:
    line_no: int
    path: str
    declared_line: int
    kind: str
    code: str
    raw: str


def parse_rows() -> list[Entry]:
    entries: list[Entry] = []
    for index, raw in enumerate(io.open(DOC, encoding="utf-8").read().splitlines(), start=1):
        match = ROW.match(raw)
        if not match:
            continue
        # 表格里的代码单元格用 `\|` 转义竖线，先替换掉再按竖线切列
        sanitized = raw.replace("\\|", "\u0000").strip().strip("|")
        cells = [cell.replace("\u0000", "|").strip() for cell in sanitized.split("|")]
        code = ""
        for cell in cells[2:]:
            found = CODE_CELL.search(cell)
            if found:
                code = found.group(1)
                break
        entries.append(
            Entry(
                line_no=index,
                path=match.group(1),
                declared_line=int(match.group(2)),
                kind=cells[1] if len(cells) > 1 else "",
                code=code,
                raw=raw,
            )
        )
    return entries


def symbol_of(code: str) -> str | None:
    text = code.strip()
    if not text:
        return None
    # `NAME = value` → NAME
    assign = re.match(r"([A-Za-z_][\w]*)\s*=", text)
    if assign:
        return assign.group(1)
    # `def name(...)` / `class name` / `name(...)` / `Type.name(...)`
    call = re.match(r"(?:def\s+|class\s+)?([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)", text)
    if not call:
        return None
    name = call.group(1)
    return name.split(".")[-1]


def param_names(code: str) -> list[str]:
    """从文档里的签名文本抽出参数名，用于在同名符号之间消歧。"""
    inside = re.search(r"\((.*)\)", code)
    if not inside:
        return []
    names = []
    for part in inside.group(1).split(","):
        token = part.strip().split(":")[0].split("=")[0].strip()
        if token and token.isidentifier() and token != "self":
            names.append(token)
    return names


def def_params(line: str) -> list[str]:
    """从源码 def 行抽参数名。"""
    inside = re.search(r"\((.*)", line)
    if not inside:
        return []
    names = []
    for part in inside.group(1).split(","):
        token = part.strip().split(":")[0].split("=")[0].strip().rstrip(")")
        if token and token.isidentifier() and token != "self":
            names.append(token)
    return names


def main() -> None:
    entries = parse_rows()
    print("解析到", len(entries), "条定义行")

    missing_file: list[Entry] = []
    missing_symbol: list[Entry] = []
    ambiguous: list[Entry] = []
    drift: list[tuple[Entry, int]] = []
    ok = 0
    fixes: list[tuple[Entry, int]] = []

    for entry in entries:
        # docs/04 里的路径相对 contexts/medical_qa/ 写（如 domain/graph/formatter.py）
        candidates = [
            ROOT / "contexts" / "medical_qa" / entry.path.replace("\\", "/"),
            ROOT / entry.path.replace("\\", "/"),
        ]
        path = next((item for item in candidates if item.exists()), None)
        if path is None:
            missing_file.append(entry)
            continue
        source = io.open(path, encoding="utf-8").read().splitlines()
        name = symbol_of(entry.code)
        if not name:
            missing_symbol.append(entry)
            continue
        pattern = re.compile(rf"\b(def|class)\s+{re.escape(name)}\b|\b{re.escape(name)}\b\s*(?::[^=]+)?=")
        hits = [index + 1 for index, text in enumerate(source) if pattern.search(text)]
        if not hits:
            missing_symbol.append(entry)
            continue
        if len(hits) > 1:
            # 同名多处：用参数名投票，唯一最优才采纳
            wanted = param_names(entry.code)
            scored = []
            for line_no in hits:
                got = def_params(source[line_no - 1])
                score = len(set(wanted) & set(got))
                scored.append((score, line_no))
            scored.sort(reverse=True)
            if wanted and scored[0][0] > scored[1][0]:
                hits = [scored[0][1]]
            elif entry.declared_line in hits:
                # 声明行本身就是其中一个同名定义：当作正确，不动
                ok += 1
                continue
            else:
                ambiguous.append(entry)
                continue
        actual = hits[0]
        if abs(actual - entry.declared_line) > 3:
            drift.append((entry, actual))
            fixes.append((entry, actual))
        else:
            ok += 1

    print(f"行号正确 {ok}；行号漂移 {len(drift)}；符号找不到 {len(missing_symbol)}；"
          f"符号不唯一 {len(ambiguous)}；文件缺失 {len(missing_file)}")

    print("\n=== 符号找不到（最要紧，说明文档写的东西已不存在）===")
    for entry in missing_symbol[:40]:
        print(f"  {entry.path}:{entry.declared_line}  `{entry.code[:60]}`  ← docs 第 {entry.line_no} 行")

    print("\n=== 行号漂移（可自动修）===")
    for entry, actual in drift[:40]:
        print(f"  {entry.path}  docs 第 {entry.line_no} 行：{entry.declared_line} → {actual}")

    (ROOT / "var" / "audit_docs04.json").write_text(
        json.dumps(
            {
                "total": len(entries),
                "ok": ok,
                "missing_symbol": [entry.raw for entry in missing_symbol],
                "missing_file": [entry.raw for entry in missing_file],
                "ambiguous": [entry.raw for entry in ambiguous],
                "drift": [
                    {"doc_line": entry.line_no, "path": entry.path,
                     "declared": entry.declared_line, "actual": actual}
                    for entry, actual in drift
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n明细写入 var/audit_docs04.json")


if __name__ == "__main__":
    main()
