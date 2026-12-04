"""参考问题数据的形状检查。

内容与标注放在 `frontend/src/lib/prompts.data.json`（由 `scripts/probe_prompts.py` 体检生成），
这里只守结构：分组数、每组条数、标注取值、`why` 是否给全。真正的能力校验要连 Neo4j，不放进单元测试。
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "frontend" / "src" / "lib" / "prompts.data.json"

GROUP_IDS = [
    "relation",
    "intersection",
    "comparison",
    "property",
    "addition",
    "paging",
    "template",
    "empty",
    "edge",
]
PATHS = {"template", "nl2cypher", "page", "none"}


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def test_groups_and_counts():
    payload = load()
    groups = payload["groups"]
    assert [group["id"] for group in groups] == GROUP_IDS
    for group in groups:
        assert group["title"]
        # 按链路分组的代价：单条一组的组会变多，这里只保证不空
        assert 1 <= len(group["items"]) <= 3, group["id"]


def test_every_item_is_annotated():
    for group in load()["groups"]:
        for item in group["items"]:
            assert item["text"].strip()
            assert item["graph"] in {"ok", "blocked"}
            assert item["path"] in PATHS, item["text"]
            if item["graph"] == "blocked":
                # 走不通的必须能说出为什么，否则第二段就只是一排灰按钮
                assert item.get("why"), item["text"]
            if "rag" in item:
                assert item["rag"] == "missing", item["text"]


def test_paired_items_explain_themselves():
    """成对出现的追问（加上发烧 / 再列出30种）必须带 why 与 paired，否则会被误灰掉。"""
    for group in load()["groups"]:
        for item in group["items"]:
            if item.get("paired"):
                assert item["why"], item["text"]
                assert item["graph"] == "blocked", item["text"]


def test_each_group_has_an_answerable_item():
    """每组至少一条实测走了图谱（边界组除外）；`path` 是探针量出来的，比 graph 标注更接近真相。"""
    for group in load()["groups"]:
        if group["id"] == "edge":
            continue
        assert any(item["path"] != "none" for item in group["items"]), group["id"]
