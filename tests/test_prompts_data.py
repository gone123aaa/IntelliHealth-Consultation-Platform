"""参考问题数据的形状检查。

内容与标注放在 `frontend/src/lib/prompts.data.json`（由 `scripts/probe_prompts.py` 体检生成），
这里只守结构：分组数、每组条数、标注取值、`why` 是否给全。真正的能力校验要连 Neo4j，不放进单元测试。
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "frontend" / "src" / "lib" / "prompts.data.json"


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def test_groups_and_counts():
    payload = load()
    groups = payload["groups"]
    assert len(groups) == 8
    assert [group["id"] for group in groups] == [
        "symptom",
        "drug",
        "diet",
        "exam",
        "tcm",
        "mind",
        "multihop",
        "edge",
    ]
    for group in groups:
        assert group["title"]
        assert len(group["items"]) == 3, group["id"]


def test_every_item_is_annotated():
    for group in load()["groups"]:
        for item in group["items"]:
            assert item["text"].strip()
            assert item["graph"] in {"ok", "blocked"}
            if item["graph"] == "blocked":
                # 走不通的必须能说出为什么，否则第二段就只是一排灰按钮
                assert item.get("why"), item["text"]
            if "rag" in item:
                assert item["rag"] == "missing", item["text"]


def test_each_group_has_a_graph_answerable_item():
    """每组至少一条图谱能走通（边界样例组除外：它本来就用来展示越界）。"""
    for group in load()["groups"]:
        if group["id"] == "edge":
            continue
        assert any(item["graph"] == "ok" for item in group["items"]), group["id"]
