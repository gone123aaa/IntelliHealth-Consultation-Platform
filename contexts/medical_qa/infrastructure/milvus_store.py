"""Milvus Lite 向量库适配器（本地文件，无需独立服务）。

职责：
- 实现 VectorPort：集合管理、批量写入、向量检索、计数与重置。
- 把 SDK 异常统一转换为 VectorUnavailableError。

主要定义：
- 常量：_TEXT_MAX。
- 类：MilvusVectorStore。
"""

from __future__ import annotations

import logging
import threading
from typing import Sequence

from contexts.medical_qa.domain.errors import VectorUnavailableError
from contexts.medical_qa.domain.model import DocumentChunk, DocumentHit
from contexts.medical_qa.domain.ports import VectorPort
from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)

_TEXT_MAX = 65535


class MilvusVectorStore(VectorPort):
    """Milvus Lite 向量库实现。

    Attributes:
        _settings: 运行配置。
        _client: 懒创建的 Milvus 客户端。
        _lock: 客户端/集合初始化锁（可重入，内部方法会嵌套取锁）。
        _collection_ready: 集合是否已加载。
    """

    def __init__(self, settings: Settings) -> None:
        """保存配置，不立即连接。

        Args:
            settings: 运行配置。
        """
        self._settings = settings
        self._client = None
        self._lock = threading.RLock()
        self._collection_ready = False

    # --- 连接与建表 ---
    def _get_client(self):
        """获取或创建 Milvus 客户端（双重检查加锁）。

        Returns:
            MilvusClient 实例。
        """
        if self._client is None:
            with self._lock:
                if self._client is None:
                    from pymilvus import MilvusClient

                    # Milvus Lite 会把该路径作为本地库目录（含 collections/databases）
                    path = self._settings.milvus_path
                    path.parent.mkdir(parents=True, exist_ok=True)
                    logger.info("opening milvus lite at %s", path)
                    self._client = MilvusClient(uri=str(path))
        return self._client

    def _ensure_collection(self) -> None:
        """确保集合存在并已加载，不存在时按固定 schema 创建。"""
        if self._collection_ready:
            return
        with self._lock:
            if self._collection_ready:
                return
            from pymilvus import DataType, MilvusClient

            client = self._get_client()
            name = self._settings.milvus_collection
            if not client.has_collection(name):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._settings.embedding_dim)
                schema.add_field("text", DataType.VARCHAR, max_length=_TEXT_MAX)
                schema.add_field("source", DataType.VARCHAR, max_length=512)
                schema.add_field("page", DataType.INT64)
                schema.add_field("title", DataType.VARCHAR, max_length=512)

                index_params = client.prepare_index_params()
                index_params.add_index(
                    field_name="vector",
                    index_type="AUTOINDEX",
                    metric_type=self._settings.milvus_metric,
                )
                client.create_collection(
                    collection_name=name, schema=schema, index_params=index_params
                )
            client.load_collection(name)
            self._collection_ready = True

    # --- 端口实现 ---
    def upsert(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> int:
        """批量写入或覆盖文本块。

        Args:
            chunks: 文本块序列。
            vectors: 与 chunks 一一对应的向量。

        Returns:
            实际写入条数。

        Raises:
            ValueError: chunks 与 vectors 长度不一致。
            VectorUnavailableError: 写入失败。
        """
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        self._ensure_collection()
        rows = [
            {
                "id": chunk.chunk_id,
                "vector": list(vector),
                "text": chunk.text[:_TEXT_MAX],
                "source": chunk.source[:512],
                "page": int(chunk.page),
                "title": chunk.title[:512],
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        try:
            self._get_client().upsert(self._settings.milvus_collection, rows)
        except Exception as exc:
            logger.warning("milvus upsert failed: %s", exc)
            raise VectorUnavailableError("milvus upsert failed", cause=exc) from exc
        return len(rows)

    def search(self, vector: Sequence[float], top_k: int) -> list[DocumentHit]:
        """按向量相似度召回文本块。

        Args:
            vector: 查询向量。
            top_k: 召回条数上限。

        Returns:
            命中列表，retriever 标记为 dense。

        Raises:
            VectorUnavailableError: 检索失败。
        """
        self._ensure_collection()
        try:
            results = self._get_client().search(
                collection_name=self._settings.milvus_collection,
                data=[list(vector)],
                limit=max(1, top_k),
                output_fields=["text", "source", "page", "title"],
            )
        except Exception as exc:
            logger.warning("milvus search failed: %s", exc)
            raise VectorUnavailableError("milvus search failed", cause=exc) from exc

        hits: list[DocumentHit] = []
        for row in (results[0] if results else []):
            entity = row.get("entity") or {}
            hits.append(
                DocumentHit(
                    chunk=DocumentChunk(
                        chunk_id=str(row.get("id")),
                        text=str(entity.get("text", "")),
                        source=str(entity.get("source", "")),
                        page=int(entity.get("page", 0)),
                        title=str(entity.get("title", "")),
                    ),
                    score=float(row.get("distance", 0.0)),
                    retriever="dense",
                    dense_score=float(row.get("distance", 0.0)),
                )
            )
        return hits

    def count(self) -> int:
        """返回集合内向量条数。

        Returns:
            当前集合行数。

        Raises:
            VectorUnavailableError: 集合不可用。
        """
        self._ensure_collection()
        try:
            stats = self._get_client().get_collection_stats(self._settings.milvus_collection)
            return int(stats.get("row_count", 0))
        except Exception as exc:
            raise VectorUnavailableError("milvus count failed", cause=exc) from exc

    def reset(self) -> None:
        """删除并重建集合。

        Raises:
            VectorUnavailableError: 重建失败。
        """
        client = self._get_client()
        name = self._settings.milvus_collection
        try:
            if client.has_collection(name):
                client.drop_collection(name)
        finally:
            self._collection_ready = False
            self._ensure_collection()
