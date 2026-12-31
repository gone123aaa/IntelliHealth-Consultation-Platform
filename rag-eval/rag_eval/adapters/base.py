"""适配器基类与通用结果归一化。

任何 RAG 项目只需要提供「问题 → top_k 命中列表」这一件事。
命中可以是 `Hit`，也可以是字典（键名见下方别名表），由 `coerce_hits` 统一转换。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from rag_eval.models import GoldenItem, Hit


class AdapterError(RuntimeError):
    """适配器调用失败（连接失败、回放缺题、返回格式不对等）。"""


_ID_KEYS = ("chunk_id", "chunkId", "id", "doc_id", "document_id", "source_id")
_SCORE_KEYS = ("score", "similarity", "distance", "bm25_score", "rerank_score")
_TEXT_KEYS = ("text", "content", "chunk", "page_content", "snippet", "chunk_text")
_SOURCE_KEYS = ("source", "file", "filename", "doc_name", "document", "title")
_PAGE_KEYS = ("page", "page_no", "page_number", "page_num")
_TITLE_KEYS = ("title", "doc_title")
_CONTAINER_KEYS = ("hits", "results", "chunks", "documents", "items")


class RetrieverAdapter:
    """检索适配器基类。

    子类至少实现 `retrieve`；可选实现 `describe`（写入报告）和 `catalog`
    （导出可标注的块目录）。
    """

    name = "base"
    variants: tuple[str, ...] = ("default",)

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "default") -> list[Hit]:
        """检索一道题。

        Args:
            item: 题目（含 id、question）。
            top_k: 期望返回的条数上限。
            variant: 评测变体（如线上路径 / 原始排序）。

        Returns:
            按排名排列的命中列表，长度不超过 top_k。

        Raises:
            AdapterError: 检索失败。
        """
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """返回写入报告的适配器信息（配置快照）。

        Returns:
        可 JSON 序列化的字典。
        """
        return {"adapter": self.name}

    def catalog(self) -> list[dict[str, Any]]:
        """导出可检索的全部块（供标注使用）。

        Returns:
            每项至少含 `chunk_id`，建议含 `source` / `page` / `text`。

        Raises:
            AdapterError: 该适配器不支持导出。
        """
        raise AdapterError(f"适配器 {self.name} 不支持导出块目录")


def _first(mapping: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _unwrap(payload: Any) -> Sequence[Any]:
    """从常见响应外壳里取出命中数组。"""
    if isinstance(payload, Mapping):
        for key in _CONTAINER_KEYS:
            if key in payload and isinstance(payload[key], Sequence) and not isinstance(payload[key], (str, bytes)):
                return payload[key]
        data = payload.get("data")
        if isinstance(data, Mapping):
            return _unwrap(data)
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            return data
        raise AdapterError(f"无法从响应中定位命中数组：{sorted(payload)[:10]}")
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        return payload
    raise AdapterError(f"命中结果必须是数组或含 hits 的对象，实际是 {type(payload).__name__}")


def coerce_hits(payload: Any, *, top_k: int | None = None) -> list[Hit]:
    """把任意适配器返回的命中数组归一化为 Hit 列表。

    Args:
        payload: Hit 列表、字典列表，或带 hits/results/chunks 外壳的对象。
        top_k: 截断上限；None 表示不截断。

    Returns:
        按原顺序编号 rank 的 Hit 列表。

    Raises:
        AdapterError: 某条命中缺少可识别的 ID。
    """
    rows = _unwrap(payload)
    hits: list[Hit] = []
    for index, row in enumerate(rows, start=1):
        if top_k is not None and index > top_k:
            break
        if isinstance(row, Hit):
            hits.append(
                Hit(
                    chunk_id=row.chunk_id,
                    rank=index,
                    score=row.score,
                    text=row.text,
                    source=row.source,
                    page=row.page,
                    title=row.title,
                )
            )
            continue
        if not isinstance(row, Mapping):
            raise AdapterError(f"第 {index} 条命中不是对象：{type(row).__name__}")
        raw_id = _first(row, _ID_KEYS)
        if raw_id is None:
            raise AdapterError(f"第 {index} 条命中缺少 chunk_id：{sorted(row)[:10]}")
        score = _first(row, _SCORE_KEYS)
        page = _first(row, _PAGE_KEYS)
        text = _first(row, _TEXT_KEYS)
        source = _first(row, _SOURCE_KEYS)
        title = _first(row, _TITLE_KEYS)
        hits.append(
            Hit(
                chunk_id=str(raw_id),
                rank=index,
                score=float(score) if isinstance(score, (int, float)) else None,
                text="" if text is None else str(text),
                source=None if source is None else str(source),
                page=int(page) if isinstance(page, (int, float)) else None,
                title=None if title is None else str(title),
            )
        )
    return hits
