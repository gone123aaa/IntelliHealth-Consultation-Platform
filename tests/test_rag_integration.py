from __future__ import annotations

import pytest

from contexts.medical_qa.application.rag_service import RagAnswerService
from contexts.medical_qa.domain.rag.retriever import HybridRetriever
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
from contexts.medical_qa.infrastructure.config import get_settings
from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
from contexts.medical_qa.infrastructure.llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def settings():
    s = get_settings()
    if not s.milvus_path.exists():
        pytest.skip("vector index not built (run: python -m contexts.medical_qa.cli ingest)")
    if not s.bm25_path.is_file():
        pytest.skip("bm25 index not built")
    return s


@pytest.fixture(scope="module")
def retriever(settings):
    embedder = BgeM3Embedder(settings)
    store = MilvusVectorStore(settings)
    lexical = Bm25Index(settings.bm25_path)
    try:
        count = store.count()
    except Exception as exc:  # 可能被摄入进程占用
        pytest.skip(f"milvus unavailable: {exc}")
    if count == 0:
        pytest.skip("empty vector collection")
    return HybridRetriever(embedder, store, lexical, final_top_k=5)


def test_vector_store_has_corpus(retriever, settings):
    assert retriever._vector.count() > 100  # type: ignore[attr-defined]


def test_hybrid_search_returns_pdf_hits(retriever):
    hits = retriever.search("高血压患者每日食盐摄入量应控制在多少")
    assert hits
    assert any(hit.chunk.source.endswith(".pdf") for hit in hits)
    assert all(hit.chunk.text.strip() for hit in hits)


def test_bm25_search_hits(retriever, settings):
    lexical = Bm25Index(settings.bm25_path)
    hits = lexical.search("食盐 高血压", top_k=5)
    assert hits
    assert hits[0].bm25_score > 0


def test_open_qa_end_to_end(retriever):
    service = RagAnswerService(retriever, DeepSeekLLM(get_settings()), top_k=5)
    answer = service.answer("高血压患者在饮食上要注意什么")
    assert answer.usable
    assert answer.evidence
    assert answer.evidence[0].kind.value == "document"
