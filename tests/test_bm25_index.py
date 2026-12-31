"""BM25 索引的热重载：重建后必须能读到新文件，失败时保留旧状态。"""

from __future__ import annotations

from pathlib import Path

import pytest

from contexts.medical_qa.domain.errors import VectorUnavailableError
from contexts.medical_qa.domain.model import DocumentChunk
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index


def make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    """构造一个最小文本块。"""
    return DocumentChunk(chunk_id=chunk_id, text=text, source="a.pdf", page=1, title="测试")


def test_reload_rereads_file(tmp_path: Path):
    path = tmp_path / "bm25.json"
    index = Bm25Index(path)
    index.build([make_chunk("1", "高血压 食盐 摄入")])
    assert index.count() == 1

    # 另一个实例写文件（模拟重建）；已加载的实例默认不会再看文件
    Bm25Index(path).build(
        [
            make_chunk("1", "高血压 食盐 摄入"),
            make_chunk("2", "糖尿病 饮食 控制"),
            make_chunk("3", "感冒 发热 咳嗽"),
        ]
    )
    assert index.count() == 1

    assert index.reload() == 3
    assert index.count() == 3
    assert index.search("糖尿病", top_k=5)[0].chunk.chunk_id == "2"


def test_reload_missing_file_keeps_old_state(tmp_path: Path):
    path = tmp_path / "bm25.json"
    index = Bm25Index(path)
    index.build([make_chunk("1", "高血压 食盐 摄入")])
    path.unlink()

    with pytest.raises(VectorUnavailableError):
        index.reload()
    # 失败不能把已经在用的索引清空
    assert index.count() == 1


def test_neighbors_follow_reading_order(tmp_path: Path):
    """邻块表按同一来源的（页码，块序号）排序，首尾块只有一个邻居。"""
    path = tmp_path / "bm25.json"
    index = Bm25Index(path)
    chunks = [
        DocumentChunk(chunk_id="doc-001-000", text="第一块", source="a.pdf", page=1),
        DocumentChunk(chunk_id="doc-001-001", text="第二块", source="a.pdf", page=1),
        DocumentChunk(chunk_id="doc-002-000", text="第三块", source="a.pdf", page=2),
        DocumentChunk(chunk_id="other-001-000", text="别的文件", source="b.pdf", page=1),
    ]
    index.build(chunks)
    assert [c.chunk_id for c in index.neighbors("doc-001-000")] == ["doc-001-001"]
    assert [c.chunk_id for c in index.neighbors("doc-001-001")] == ["doc-001-000", "doc-002-000"]
    assert [c.chunk_id for c in index.neighbors("doc-002-000")] == ["doc-001-001"]
    assert [c.chunk_id for c in index.neighbors("other-001-000")] == []
    assert index.neighbors("not-exists") == []
