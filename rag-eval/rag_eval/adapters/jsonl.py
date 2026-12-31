"""录制回放适配器：评测任意 RAG，只要先把它对每个问题的检索结果导出成 JSONL。

文件支持两种写法：
- JSONL：每行一个对象 `{"id": "q001", "question": "...", "hits": [...]}`
- JSON 数组：上面对象的数组

`id` / `question` 至少给一个；运行时优先按题号匹配，再按问题原文匹配。
每条 hit 支持 `chunk_id` / `score` / `text` / `source` / `page` 等字段（见 base.py 别名表）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_eval.adapters.base import AdapterError, RetrieverAdapter, coerce_hits
from rag_eval.models import GoldenItem, Hit


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AdapterError(f"回放文件不存在：{path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise AdapterError(f"回放文件为空：{path}")
    records: list[dict[str, Any]] = []
    if text.startswith("["):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"回放文件不是合法 JSON：{exc}") from exc
        if not isinstance(payload, list):
            raise AdapterError("回放 JSON 顶层必须是数组")
        records = payload
    else:
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AdapterError(f"回放文件第 {line_no} 行不是合法 JSON：{exc}") from exc
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise AdapterError(f"回放第 {index} 条不是对象")
    return records


class JsonlAdapter(RetrieverAdapter):
    """从预先录制的命中结果回放，不调用任何 RAG 服务。"""

    name = "jsonl"
    variants: tuple[str, ...] = ("default",)

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._by_id: dict[str, list[Any]] = {}
        self._by_question: dict[str, list[Any]] = {}
        for record in _load_records(self._path):
            hits = record.get("hits", record.get("results", []))
            record_id = record.get("id", record.get("question_id"))
            question = record.get("question", record.get("query"))
            if record_id is not None:
                self._by_id[str(record_id)] = hits
            if question is not None:
                self._by_question[str(question).strip()] = hits

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "default") -> list[Hit]:
        hits = self._by_id.get(item.id)
        if hits is None:
            hits = self._by_question.get(item.question.strip())
        if hits is None:
            raise AdapterError(f"回放文件里没有题 {item.id}（{item.question}）的检索记录")
        return coerce_hits(hits, top_k=top_k)

    def describe(self) -> dict[str, Any]:
        return {"adapter": "jsonl", "file": str(self._path), "questions": len(self._by_id) or len(self._by_question)}
