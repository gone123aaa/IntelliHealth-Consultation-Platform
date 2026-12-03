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
