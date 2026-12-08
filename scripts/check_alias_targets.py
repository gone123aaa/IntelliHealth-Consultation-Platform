"""核对别名目标是否真的存在于图谱（只读一次 Neo4j，不碰 Milvus）。

用法：
    python scripts/check_alias_targets.py
输出：`var/alias_targets.md`
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neo4j import GraphDatabase  # noqa: E402

from contexts.medical_qa.infrastructure.config import get_settings  # noqa: E402

# 待核的候选名：别名右侧希望写成的标准名
CANDIDATES = [
    "咽痛",
    "咽喉痛",
    "嗓子疼",
    "眼干涩",
    "眼干",
    "眼睛干涩",
    "CT检查",
    "CT",
    "食欲不振",
    "食欲不佳",
    "面色苍白",
    "脸色苍白",
    "发烧",
    "发热",
    "恶心",
    "想吐",
]


def main() -> int:
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    lines = ["# 别名目标核对", "", "| 候选名 | 标签 | 是否存在于图谱 |", "| --- | --- | --- |"]
    with driver.session(database=settings.neo4j_database) as session:
        for name in CANDIDATES:
            rows = session.run(
                "MATCH (n) WHERE n.name = $name RETURN labels(n)[0] AS label, n.name AS name LIMIT 5",
                name=name,
            ).data()
            if rows:
                labels = "、".join(sorted({row["label"] or "?" for row in rows}))
                lines.append(f"| {name} | {labels} | ✅ |")
            else:
                lines.append(f"| {name} | — | ❌ |")
    driver.close()
    out = ROOT / "var" / "alias_targets.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
