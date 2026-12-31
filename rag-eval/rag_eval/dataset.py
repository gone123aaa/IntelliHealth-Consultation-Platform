"""黄金测试集读取与校验。

数据集 JSON 结构：

```json
{
  "dataset_version": "v1",
  "note": "说明",
  "corpus_fingerprint": {"collection": "...", "chunk_count": 791},
  "items": [
    {
      "id": "q001",
      "question": "问题",
      "relevant_chunk_ids": ["0f8c7aa0-001-000"],
      "answerable": true,
      "category": "简单事实",
      "topic": "主题",
      "reference": "参考答案（可选）",
      "note": "备注（可选）"
    }
  ]
}
```
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_eval.models import GoldenItem, GoldenSet


class DatasetError(ValueError):
    """黄金集格式或内容不合法。"""


def _as_str_tuple(value: Any, field_name: str, item_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise DatasetError(f"{item_id}: {field_name} 必须是字符串数组")
    result: list[str] = []
    for raw in value:
        if not isinstance(raw, str) or not raw.strip():
            raise DatasetError(f"{item_id}: {field_name} 里有空值或非字符串")
        result.append(raw.strip())
    return tuple(result)


def parse_golden(payload: Any) -> GoldenSet:
    """从已解析的 JSON 对象构造黄金集并校验。

    Args:
        payload: json.load 的结果。

    Returns:
        校验后的 GoldenSet。

    Raises:
        DatasetError: 结构或字段不合法。
    """
    if not isinstance(payload, dict):
        raise DatasetError("数据集顶层必须是对象")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise DatasetError("items 必须是非空数组")
    fingerprint = payload.get("corpus_fingerprint") or {}
    if not isinstance(fingerprint, dict):
        raise DatasetError("corpus_fingerprint 必须是对象")

    items: list[GoldenItem] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            raise DatasetError(f"第 {index} 题不是对象")
        item_id = raw.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise DatasetError(f"第 {index} 题缺少 id")
        item_id = item_id.strip()
        if item_id in seen:
            raise DatasetError(f"题目 id 重复：{item_id}")
        seen.add(item_id)

        question = raw.get("question")
        if not isinstance(question, str) or not question.strip():
            raise DatasetError(f"{item_id}: question 不能为空")

        relevant = _as_str_tuple(raw.get("relevant_chunk_ids"), "relevant_chunk_ids", item_id)
        # 未显式给 answerable 时，按「有没有标准相关块」推断；给了就以显式值为准
        answerable_raw = raw.get("answerable")
        if answerable_raw is None:
            answerable = bool(relevant)
        elif isinstance(answerable_raw, bool):
            answerable = answerable_raw
        else:
            raise DatasetError(f"{item_id}: answerable 必须是布尔值")

        if answerable and not relevant:
            raise DatasetError(f"{item_id}: 可答题必须至少有一个 relevant_chunk_ids")
        if not answerable and relevant:
            raise DatasetError(f"{item_id}: 无答案题的 relevant_chunk_ids 必须为空")

        items.append(
            GoldenItem(
                id=item_id,
                question=question.strip(),
                relevant_chunk_ids=relevant,
                answerable=answerable,
                category=str(raw.get("category") or "未分类"),
                topic=str(raw.get("topic") or "未分类"),
                reference=str(raw.get("reference") or ""),
                note=str(raw.get("note") or ""),
            )
        )

    version = str(payload.get("dataset_version") or payload.get("version") or "unversioned")
    return GoldenSet(
        dataset_version=version,
        items=tuple(items),
        note=str(payload.get("note") or ""),
        corpus_fingerprint=fingerprint,
    )


def load_golden(path: str | Path) -> GoldenSet:
    """从文件读取黄金测试集。

    Args:
        path: JSON 文件路径。

    Returns:
        校验后的 GoldenSet。

    Raises:
        DatasetError: 文件缺失、JSON 解析失败或内容不合法。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetError(f"数据集不存在：{file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"数据集不是合法 JSON：{exc}") from exc
    return parse_golden(payload)


def summarize_golden(golden: GoldenSet) -> dict[str, Any]:
    """统计黄金集概况，供 validate 命令与报告使用。

    Args:
        golden: 黄金测试集。

    Returns:
        含题量、可答/无答案数、题型与主题分布的字典。
    """
    answerable = [item for item in golden.items if item.answerable]
    categories: dict[str, int] = {}
    topics: dict[str, int] = {}
    for item in golden.items:
        categories[item.category] = categories.get(item.category, 0) + 1
        topics[item.topic] = topics.get(item.topic, 0) + 1
    return {
        "dataset_version": golden.dataset_version,
        "total": len(golden.items),
        "answerable": len(answerable),
        "unanswerable": len(golden.items) - len(answerable),
        "categories": categories,
        "topics": topics,
        "corpus_fingerprint": dict(golden.corpus_fingerprint),
    }
