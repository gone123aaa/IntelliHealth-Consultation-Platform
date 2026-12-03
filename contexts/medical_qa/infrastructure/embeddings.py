"""BGE-M3 本地向量化（sentence-transformers，CPU 可用）。

职责：
- 实现 EmbeddingPort：批量编码文档与单条编码查询。
- 懒加载模型，避免服务启动即占用 2GB 内存。
- 把模型缺失/编码失败统一转换为 EmbeddingUnavailableError。

主要定义：
- 类：BgeM3Embedder。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Sequence

from contexts.medical_qa.domain.errors import EmbeddingUnavailableError
from contexts.medical_qa.domain.ports import EmbeddingPort
from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)


class BgeM3Embedder(EmbeddingPort):
    """BGE-M3 向量化实现。

    Attributes:
        _settings: 运行配置。
        _model: 懒加载的 SentenceTransformer。
        _lock: 模型加载锁。
    """

    def __init__(self, settings: Settings) -> None:
        """保存配置，不立即加载模型。

        Args:
            settings: 运行配置。
        """
        self._settings = settings
        self._model = None
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        """返回向量维度。

        Returns:
            配置中的稠密向量维度（1024）。
        """
        return self._settings.embedding_dim

    def warmup(self) -> None:
        """预热：加载模型并编码一条短文本。

        首次检索要现场加载模型（CPU 上实测 12–22 秒），会让第一个用户等到超时。
        启动时在后台线程调用本方法，把这段等待移出请求路径。
        失败只记日志——预热失败不影响后续按需加载。
        """
        try:
            started = time.perf_counter()
            self.embed_query("预热")
            logger.info("embedding warmup done in %.1fs", time.perf_counter() - started)
        except Exception:
            logger.warning("embedding warmup failed", exc_info=True)

    def _get_model(self):
        """获取或加载模型（双重检查加锁）。

        Returns:
            SentenceTransformer 实例。

        Raises:
            EmbeddingUnavailableError: 模型目录不存在。
        """
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    path = self._settings.embedding_path
                    if not path.exists():
                        raise EmbeddingUnavailableError(f"embedding model missing: {path}")
                    logger.info("loading embedding model from %s", path)
                    self._model = SentenceTransformer(
                        str(path),
                        device=self._settings.embedding_device,
                        trust_remote_code=True,
                    )
        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        """编码一组文本（内部方法）。

        Args:
            texts: 待编码文本序列。

        Returns:
            与输入顺序一致的向量列表；输入为空时返回空列表。

        Raises:
            EmbeddingUnavailableError: 模型缺失或编码失败。
        """
        if not texts:
            return []
        try:
            model = self._get_model()
            vectors = model.encode(
                list(texts),
                batch_size=self._settings.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            logger.warning("embedding failed: %s", exc)
            raise EmbeddingUnavailableError("embedding failed", cause=exc) from exc
        return [vector.tolist() for vector in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文档文本。

        Args:
            texts: 待编码文本序列。

        Returns:
            向量列表；输入为空时返回空列表。

        Raises:
            EmbeddingUnavailableError: 编码失败。
        """
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        """编码单条查询文本。

        Args:
            text: 查询文本。

        Returns:
            单条稠密向量。

        Raises:
            EmbeddingUnavailableError: 编码失败或结果为空。
        """
        vectors = self._encode([text])
        if not vectors:
            raise EmbeddingUnavailableError("empty query embedding")
        return vectors[0]
