"""本仓库（大健康 AI 智能问述平台）RAG 文献检索的适配器。

不复制任何检索逻辑，直接复用主项目的 `HybridRetriever` / `BgeM3Embedder` /
`MilvusVectorStore` / `Bm25Index`，按主项目 `.env` 里的同一套参数构造。

三个评测变体（`variant`）：
- `online`：线上真实路径——dense 召回 + 相似度阈值 + 过线候选的 BM25 RRF 重排（`lexical_rerank`）+ 截断。
- `raw`：dense 原始排序——阈值置 0、不做重排，不丢低分块；用于区分「排不出来」还是「被阈值拦掉」。
- `bm25`：关键词路——线上用于故障兜底与过线重排，这里只作独立对照。

主项目根目录定位顺序：参数 > 环境变量 `XINGLIN_PROJECT_ROOT` > 从当前目录向上找 >
从本文件向上找（标记是 `contexts/medical_qa`）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from rag_eval.adapters.base import AdapterError, RetrieverAdapter
from rag_eval.models import GoldenItem, Hit

_MARKER = Path("contexts") / "medical_qa" / "domain" / "rag" / "retriever.py"


def _find_project_root(explicit: str | Path | None = None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
        if not (root / _MARKER).is_file():
            raise AdapterError(f"{root} 不是主项目根目录（缺少 {_MARKER}）")
        return root
    env = os.environ.get("XINGLIN_PROJECT_ROOT")
    if env:
        return _find_project_root(env)
    candidates: list[Path] = []
    for start in (Path.cwd(), Path(__file__).resolve()):
        candidates.extend([start, *start.parents])
    for candidate in candidates:
        if (candidate / _MARKER).is_file():
            return candidate
    raise AdapterError(
        "找不到主项目根目录；请在项目内运行，或设置环境变量 XINGLIN_PROJECT_ROOT"
    )


def _to_hit(rank: int, raw: Any) -> Hit:
    chunk = raw.chunk
    return Hit(
        chunk_id=chunk.chunk_id,
        rank=rank,
        score=float(raw.score) if raw.score is not None else None,
        text=chunk.text,
        source=chunk.source or None,
        page=chunk.page or None,
        title=chunk.title or None,
    )


class XinglinAdapter(RetrieverAdapter):
    """大健康项目文献检索适配器。"""

    name = "xinglin"
    variants: tuple[str, ...] = ("online", "raw", "bm25")

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        min_score: float | None = None,
        recall_top_k: int | None = None,
        final_top_k: int | None = None,
    ) -> None:
        self._root = _find_project_root(project_root)
        if str(self._root) not in sys.path:
            sys.path.insert(0, str(self._root))

        from contexts.medical_qa.domain.rag.retriever import HybridRetriever
        from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
        from contexts.medical_qa.infrastructure.config import get_settings
        from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
        from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore

        settings = get_settings()
        self._settings = settings
        self._embedder = BgeM3Embedder(settings)
        self._vector = MilvusVectorStore(settings)
        self._bm25 = Bm25Index(settings.bm25_path)
        self._recall = int(recall_top_k or settings.vector_topk)
        self._final = int(final_top_k or settings.final_topk)
        self._min_score = (
            float(settings.retrieval_min_score) if min_score is None else float(min_score)
        )
        self._rrf_k = settings.rrf_k
        self._online = HybridRetriever(
            self._embedder,
            self._vector,
            self._bm25,
            recall_top_k=self._recall,
            rrf_k=self._rrf_k,
            final_top_k=self._final,
            min_score=self._min_score,
            lexical_rerank=getattr(settings, "retrieval_lexical_rerank", True),
        )
        self._raw_cache: dict[int, HybridRetriever] = {}

    def _raw_retriever(self, top_k: int) -> Any:
        retriever = self._raw_cache.get(top_k)
        if retriever is None:
            from contexts.medical_qa.domain.rag.retriever import HybridRetriever

            retriever = HybridRetriever(
                self._embedder,
                self._vector,
                self._bm25,
                recall_top_k=max(self._recall, top_k),
                rrf_k=self._rrf_k,
                final_top_k=top_k,
                min_score=0.0,
                lexical_rerank=False,  # raw 变体保持 dense 原始排序
            )
            self._raw_cache[top_k] = retriever
        return retriever

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "online") -> list[Hit]:
        if variant not in self.variants:
            raise AdapterError(f"xinglin 适配器不支持变体 {variant}，可选 {self.variants}")
        if variant == "bm25":
            try:
                raw_hits = self._bm25.search(item.question, top_k)[:top_k]
            except Exception as exc:
                raise AdapterError(f"BM25 检索失败：{exc}") from exc
            return [_to_hit(rank, hit) for rank, hit in enumerate(raw_hits, start=1)]

        retriever = self._online if variant == "online" else self._raw_retriever(top_k)
        try:
            result = retriever.retrieve(item.question, top_k=top_k)
        except Exception as exc:
            raise AdapterError(f"检索失败：{exc}") from exc
        if result.unavailable:
            raise AdapterError("向量路与关键词路均不可用")
        return [_to_hit(rank, hit) for rank, hit in enumerate(list(result.hits)[:top_k], start=1)]

    def describe(self) -> dict[str, Any]:
        settings = self._settings
        corpus: dict[str, Any] = {}
        manifest_path = self._root / "var" / "ingest_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                corpus = {
                    "created_at": manifest.get("created_at"),
                    "collection": manifest.get("collection"),
                    "chunk_size": manifest.get("chunk_size"),
                    "chunk_overlap": manifest.get("chunk_overlap"),
                    "embedding_dim": manifest.get("embedding_dim"),
                    "embedding_model": manifest.get("embedding_model"),
                }
            except (OSError, json.JSONDecodeError):
                corpus = {}
        bm25_path = settings.bm25_path
        if bm25_path.is_file():
            try:
                index = json.loads(bm25_path.read_text(encoding="utf-8"))
                corpus["chunk_count"] = len(index.get("chunks", []))
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "adapter": "xinglin",
            "project_root": str(self._root),
            "collection": settings.milvus_collection,
            "milvus_path": str(settings.milvus_path),
            "embedding_model_path": str(settings.embedding_path),
            "min_score": self._min_score,
            "recall_top_k": self._recall,
            "final_top_k": self._final,
            "lexical_rerank": getattr(settings, "retrieval_lexical_rerank", True),
            "corpus": corpus,
        }

    def catalog(self) -> list[dict[str, Any]]:
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise AdapterError(f"缺少 pymilvus，无法导出块目录：{exc}") from exc
        settings = self._settings
        try:
            client = MilvusClient(uri=str(settings.milvus_path))
            try:
                client.load_collection(settings.milvus_collection)
                rows = client.query(
                    collection_name=settings.milvus_collection,
                    filter="",
                    output_fields=["id", "text", "source", "page", "title"],
                    limit=16384,
                )
            finally:
                try:
                    client.close()
                except Exception:
                    pass
        except Exception as exc:
            raise AdapterError(f"读取向量库失败：{exc}") from exc
        chunks = [
            {
                "chunk_id": str(row.get("id", "")),
                "source": str(row.get("source", "")),
                "page": int(row.get("page", 0) or 0),
                "title": str(row.get("title", "")),
                "text": str(row.get("text", "")),
            }
            for row in rows
        ]
        chunks.sort(key=lambda row: (row["source"], row["page"], row["chunk_id"]))
        return chunks
