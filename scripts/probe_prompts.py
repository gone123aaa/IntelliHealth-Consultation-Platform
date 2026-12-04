"""参考问题的能力体检：断言前端标注与真实能力一致。

`frontend/src/lib/prompts.data.json` 里每条参考问题都带 `graph` / `rag` 标注，
本脚本用项目自己的实体链接器、意图分类器、图谱资格门槛与 BM25 索引重算一遍：

- `graph`：链接到实体 + 意图命中图谱关系 + 门槛放行 → `ok`，否则 `blocked`；
- `rag`：BM25 零命中（分数为 0）→ `missing`，否则不标。

用法::

    python scripts/probe_prompts.py           # 只体检，打印表格
    python scripts/probe_prompts.py --check   # 体检并与 JSON 里的标注比对，不一致时退出码 1
    python scripts/probe_prompts.py --write   # 把体检结果写回 JSON

只读：Neo4j 只取名称目录，BM25 只读本地索引文件。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contexts.medical_qa.domain.graph.gate import decide  # noqa: E402
from contexts.medical_qa.domain.intent.classifier import IntentClassifier  # noqa: E402
from contexts.medical_qa.domain.intent.entity_linker import EntityLinker  # noqa: E402
from contexts.medical_qa.domain.model import Question  # noqa: E402
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index  # noqa: E402
from contexts.medical_qa.infrastructure.config import get_settings  # noqa: E402
from contexts.medical_qa.infrastructure.neo4j_graph import (  # noqa: E402
    Neo4jEntityCatalog,
    Neo4jGraph,
)
from contexts.medical_qa.interfaces.container import build_container  # noqa: E402

DATA = ROOT / "frontend" / "src" / "lib" / "prompts.data.json"


def _demo_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """取出 `demo` 段里所有模式下的条目。

    演示题按模式组织（`{"rag": [...], "graph": [...]}`），不是一个 groups 列表；
    这里摊平，好让同一套体检逻辑覆盖到它们——否则演示题的能力标注会一直是手写的。

    Args:
        payload: `prompts.data.json` 的完整内容。

    Returns:
        摊平后的条目列表；没有 demo 段时返回空列表。
    """
    demo = payload.get("demo") or {}
    return [
        item
        for mode, items in demo.items()
        if mode != "_note" and isinstance(items, list)
        for item in items
        if isinstance(item, dict) and "text" in item
    ]


def measure(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐条重算 graph / rag 标注。

    Args:
        items: JSON 里的条目（含 `text`）。

    Returns:
        与输入等长的结果列表，每项有 `text` / `graph` / `rag` / `intent` / `reason`。
    """
    settings = get_settings()
    graph = Neo4jGraph(settings)
    try:
        catalog = Neo4jEntityCatalog(graph).names()
    finally:
        graph.close()

    linker = EntityLinker(catalog)
    classifier = IntentClassifier()
    bm25 = Bm25Index(settings.bm25_path)

    results: list[dict[str, Any]] = []
    for item in items:
        text = item["text"]
        entities = linker.link(text)
        question = Question(original=text, entities=tuple(entities))
        classified = classifier.classify(question)
        decision = decide(classified.intent, entities)
        hits = bm25.search(text, 1)
        results.append(
            {
                "text": text,
                "graph": "ok" if decision.allowed else "blocked",
                "reason": decision.reason or "intent_anchor",
                "intent": classified.intent.value,
                "rag": "ok" if hits else "missing",
            }
        )
    return results


def measure_paths(
    groups: list[dict[str, Any]],
) -> dict[str, dict[str, str | None]]:
    """用真实召回量每一条参考问题实际走哪条路。

    整组按顺序跑，并组内保留上一轮（问题、答案、语句）：成对的参考问题
    （「再加上发烧」「再列出30种」）只有带上文才量得出真实路径。

    Args:
        groups: JSON 里的分组（含 `items`）。

    Returns:
        {问题: {"path": ..., "gate": ...}}。
    """
    container = build_container()
    qa = container.qa
    if qa is None:
        return {}
    out: dict[str, dict[str, str | None]] = {}
    for group in groups:
        history: tuple[tuple[str, str], ...] = ()
        previous_cypher: str | None = None
        previous_text: str | None = None
        for item in group["items"]:
            history = (
                (("user", previous_text), ("assistant", previous_answer))
                if previous_text is not None
                else ()
            )
            answer = qa.answer(
                item["text"],
                mode="graph",
                history=history,
                previous_cypher=previous_cypher,
            )
            out[item["text"]] = {
                "path": answer.graph_path or "none",
                "gate": answer.gate,
            }
            previous_text = item["text"]
            previous_answer = answer.text
            previous_cypher = answer.cypher
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="体检参考问题的能力标注")
    parser.add_argument("--check", action="store_true", help="与 JSON 标注比对，不一致时退出码 1")
    parser.add_argument("--write", action="store_true", help="把体检结果写回 JSON")
    parser.add_argument(
        "--paths", action="store_true", help="额外跑真实召回，量 path（每条一次模型调用）"
    )
    args = parser.parse_args()

    payload = json.loads(DATA.read_text(encoding="utf-8"))
    group_items = [item for group in payload["groups"] for item in group["items"]]
    demo_items = _demo_items(payload)
    flat = [*group_items, *demo_items]
    measured = {row["text"]: row for row in measure(flat)}
    paths = measure_paths(payload["groups"]) if args.paths else {}

    mismatches: list[str] = []
    for item in flat:
        row = measured[item["text"]]
        path = paths.get(item["text"], {})
        print(
            f"{row['graph']:<8} {row['rag']:<8} {path.get('path', '-'):<10} "
            f"{row['intent']:<24} {item['text']}"
        )
        if row["graph"] != item.get("graph"):
            mismatches.append(
                f"{item['text']}: graph 标注 {item.get('graph')} → 实测 {row['graph']}"
                f"（{row['reason']}）"
            )
        declared_rag = item.get("rag", "ok")
        if row["rag"] != declared_rag:
            mismatches.append(f"{item['text']}: rag 标注 {declared_rag} → 实测 {row['rag']}")
        if path and path["path"] != item.get("path"):
            mismatches.append(
                f"{item['text']}: path 标注 {item.get('path')} → 实测 {path['path']}"
            )

    if args.write:
        for item in flat:
            row = measured[item["text"]]
            item["graph"] = row["graph"]
            if row["rag"] == "missing":
                item["rag"] = "missing"
            else:
                item.pop("rag", None)
            measured_path = paths.get(item["text"], {}).get("path")
            if measured_path:
                item["path"] = measured_path
        DATA.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n已写回 {DATA.relative_to(ROOT)}（{len(flat)} 条）")
        return 0

    if mismatches:
        print(f"\n{len(mismatches)} 处标注与实际能力不一致：")
        for line in mismatches:
            print(f"  - {line}")
        return 1

    print(f"\n{len(flat)} 条标注与实测一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
