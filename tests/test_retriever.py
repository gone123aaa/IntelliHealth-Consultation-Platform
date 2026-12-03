from __future__ import annotations

import pytest

from contexts.medical_qa.domain.errors import VectorUnavailableError
from contexts.medical_qa.domain.model import DocumentChunk, DocumentHit
from contexts.medical_qa.domain.rag.retriever import (
    HybridRetriever,
    degradation_notes,
    retrieve_detailed,
    rrf_fuse,
)
from tests.fake_ports import FakeEmbedding, FakeLexical, FakeVector, make_hit


def hit(
    chunk_id: str,
    score: float = 1.0,
    retriever: str = "dense",
    dense_score: float | None = None,
    bm25_score: float | None = None,
) -> DocumentHit:
    return DocumentHit(
        chunk=DocumentChunk(chunk_id=chunk_id, text=f"文本{chunk_id}", source="s.pdf", page=1),
        score=score,
        retriever=retriever,
        dense_score=dense_score,
        bm25_score=bm25_score,
    )


def test_rrf_prefers_items_in_both_lists():
    dense = [hit("a"), hit("b"), hit("c")]
    sparse = [hit("c"), hit("d"), hit("a")]
    fused = rrf_fuse([dense, sparse], k=60, top_k=4)
    ids = [h.chunk.chunk_id for h in fused]
    assert ids[0] in {"a", "c"}
    assert set(ids[:2]) == {"a", "c"}
    assert all(h.retriever == "fused" for h in fused)


def test_rrf_respects_top_k():
    dense = [hit(str(i)) for i in range(10)]
    sparse = [hit(str(i)) for i in range(5, 15)]
    assert len(rrf_fuse([dense, sparse], top_k=3)) == 3


def test_rrf_keeps_scores():
    fused = rrf_fuse([[hit("a", dense_score=0.9)], [hit("a", bm25_score=3.2)]], top_k=1)
    assert fused[0].dense_score == 0.9
    assert fused[0].bm25_score == 3.2
    assert fused[0].score > 0


def test_dense_only_ignores_lexical_results():
    """正常路径只走向量路：BM25 结果不参与融合（2026-12-03 起）。"""
    lexical = FakeLexical([make_hit(text="关键词结果", chunk_id="b1")])
    vector = FakeVector([make_hit(text="向量结果", chunk_id="v1")])
    retriever = HybridRetriever(FakeEmbedding(), vector, lexical, final_top_k=5)
    hits = retriever.search("高血压")
    assert [h.chunk.chunk_id for h in hits] == ["v1"]
    assert hits[0].retriever == "dense"


def test_lexical_is_not_queried_when_dense_works():
    """关键词路是兜底，不是常态：向量路正常时不该被调用。"""

    class SpyLexical(FakeLexical):
        def __init__(self, hits=()):
            super().__init__(hits)
            self.calls = 0

        def search(self, query: str, top_k: int):
            self.calls += 1
            return super().search(query, top_k)

    spy = SpyLexical([make_hit(chunk_id="b1")])
    retriever = HybridRetriever(FakeEmbedding(), FakeVector([make_hit(chunk_id="v1")]), spy)
    retriever.search("高血压")
    assert spy.calls == 0


def test_chunks_below_threshold_are_dropped():
    dense = [hit("keep", score=0.7, dense_score=0.7), hit("drop", score=0.4, dense_score=0.4)]
    retriever = HybridRetriever(FakeEmbedding(), FakeVector(dense), FakeLexical())
    assert [h.chunk.chunk_id for h in retriever.search("高血压")] == ["keep"]


def test_apply_overrides_moves_threshold():
    dense = [hit("c1", score=0.6, dense_score=0.6)]
    retriever = HybridRetriever(FakeEmbedding(), FakeVector(dense), FakeLexical())
    assert [h.chunk.chunk_id for h in retriever.search("x")] == ["c1"]
    retriever.apply_overrides(min_score=0.8)
    assert retriever.search("x") == []


def test_hybrid_degrades_when_dense_fails():
    class BrokenVector(FakeVector):
        def search(self, vector, top_k):
            from contexts.medical_qa.domain.errors import VectorUnavailableError

            raise VectorUnavailableError("down")

    lexical = FakeLexical([make_hit(chunk_id="b1")])
    retriever = HybridRetriever(FakeEmbedding(), BrokenVector(), lexical, final_top_k=3)
    hits = retriever.search("高血压")
    assert [h.chunk.chunk_id for h in hits] == ["b1"]
    assert hits[0].retriever == "bm25"


def test_hybrid_returns_empty_when_both_empty():
    retriever = HybridRetriever(FakeEmbedding(), FakeVector(), FakeLexical())
    assert retriever.search("高血压") == []


# --- 故障语义：服务挂了 ≠ 没有资料（需求 12.2）---


class BrokenVector(FakeVector):
    def search(self, vector, top_k):
        raise VectorUnavailableError("milvus down")


class BrokenLexical(FakeLexical):
    def search(self, query, top_k):
        raise VectorUnavailableError("bm25 index missing")


def test_search_raises_when_both_channels_fail():
    retriever = HybridRetriever(FakeEmbedding(), BrokenVector(), BrokenLexical())
    with pytest.raises(VectorUnavailableError):
        retriever.search("高血压")


def test_retrieve_reports_dense_failure_without_losing_sparse_hits():
    lexical = FakeLexical([make_hit(chunk_id="b1")])
    result = HybridRetriever(FakeEmbedding(), BrokenVector(), lexical).retrieve("高血压")
    assert result.failed == ("dense",)
    assert result.degraded is True
    assert result.unavailable is False
    assert [hit.chunk.chunk_id for hit in result.hits] == ["b1"]


def test_retrieve_marks_unavailable_when_both_fail():
    result = HybridRetriever(FakeEmbedding(), BrokenVector(), BrokenLexical()).retrieve("高血压")
    assert result.unavailable is True
    assert result.hits == ()


def test_empty_result_without_failure_is_not_unavailable():
    # 两路都正常但确实没有召回：这是「没有资料」，不是「服务挂了」
    result = HybridRetriever(FakeEmbedding(), FakeVector(), FakeLexical()).retrieve("高血压")
    assert result.hits == ()
    assert result.degraded is False
    assert result.unavailable is False


def test_degradation_notes_wording():
    assert degradation_notes(()) == []
    assert degradation_notes(("dense",)) == ["向量检索不可用，已降级为关键词检索"]
    assert degradation_notes(("sparse",)) == ["关键词检索不可用，已降级为向量检索"]
    assert degradation_notes(("dense", "sparse")) == ["向量检索与关键词检索均不可用"]


def test_retrieve_detailed_falls_back_to_search_only_retriever():
    class SearchOnly:
        def search(self, query: str, *, top_k=None):
            return [make_hit(chunk_id="x1")]

    result = retrieve_detailed(SearchOnly(), "高血压")
    assert [hit.chunk.chunk_id for hit in result.hits] == ["x1"]
    assert result.failed == ()

