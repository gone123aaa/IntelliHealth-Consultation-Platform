"""BM25 稀疏检索：jieba 分词 + rank_bm25，索引持久化为 JSON。

职责：
- 实现 LexicalPort：构建索引、关键词检索、计数与清理。
- 把索引读写异常统一转换为 VectorUnavailableError。

主要定义：
- 常量：_STOPWORDS。
- 函数：tokenize（中文分词 + 过滤）。
- 类：Bm25Index。
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Sequence

from contexts.medical_qa.domain.errors import VectorUnavailableError
from contexts.medical_qa.domain.model import DocumentChunk, DocumentHit
from contexts.medical_qa.domain.ports import LexicalPort

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "对", "有", "也", "就", "都", "而", "及其",
    "可以", "可能", "以及", "一个", "进行", "通过", "这种", "这些", "患者", "治疗",
}


def tokenize(text: str) -> list[str]:
    """把文本切成检索用词项。

    使用 jieba 分词，过滤单字、停用词与纯标点词项。

    Args:
        text: 待分词文本。

    Returns:
        词项列表；无有效词项时返回空列表。
    """
    import jieba

    tokens = []
    for word in jieba.lcut(text):
        word = word.strip().lower()
        if len(word) < 2 or word in _STOPWORDS:
            continue
        if all(ch in "，。、；：！？（）()【】[]%·-—…“”\"' \t\n" for ch in word):
            continue
        tokens.append(word)
    return tokens


class Bm25Index(LexicalPort):
    """BM25 索引实现（内存对象 + JSON 持久化）。

    Attributes:
        _path: 索引文件路径。
        _chunks: 文档块列表。
        _tokens: 与 _chunks 对应的词项列表。
        _bm25: BM25Okapi 实例。
        _neighbors: chunk_id → 阅读序前后相邻块（同来源），用于 small-to-big 上下文扩展。
        _lock: 读写锁（可重入：search 持锁时仍会调用 ensure_loaded）。
        _loaded: 是否已加载。
    """

    def __init__(self, path: Path) -> None:
        """初始化空索引。

        Args:
            path: 索引 JSON 文件路径。
        """
        self._path = path
        self._chunks: list[DocumentChunk] = []
        self._tokens: list[list[str]] = []
        self._neighbors: dict[str, list[DocumentChunk]] = {}
        self._bm25 = None
        self._lock = threading.RLock()
        self._loaded = False

    # --- 构建与持久化 ---
    def build(self, chunks: Sequence[DocumentChunk]) -> int:
        """用给定文本块重建索引并持久化。

        Args:
            chunks: 全量文本块。

        Returns:
            索引内文档数。
        """
        from rank_bm25 import BM25Okapi

        tokens = [tokenize(chunk.text) for chunk in chunks]
        corpus = [item or ["空"] for item in tokens]
        bm25 = BM25Okapi(corpus)
        with self._lock:
            self._chunks = list(chunks)
            self._tokens = tokens
            self._bm25 = bm25
            self._rebuild_neighbors()
            self._loaded = True
            self._save()
            return len(self._chunks)

    def _save(self) -> None:
        """原子写入索引文件（先写临时文件再替换）。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source": c.source,
                    "page": c.page,
                    "title": c.title,
                }
                for c in self._chunks
            ],
            "tokens": self._tokens,
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def _load(self) -> None:
        """从磁盘加载索引（调用方需持有 `_lock`）。

        先解析到局部变量再整体赋值，避免解析中途失败把内存索引改成半新半旧。

        Raises:
            VectorUnavailableError: 索引文件不存在或内容损坏。
        """
        from rank_bm25 import BM25Okapi

        if not self._path.is_file():
            raise VectorUnavailableError("bm25 index not built")
        data = json.loads(self._path.read_text(encoding="utf-8"))
        chunks = [
            DocumentChunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                source=item["source"],
                page=int(item.get("page", 0)),
                title=item.get("title", ""),
            )
            for item in data.get("chunks", [])
        ]
        tokens = data.get("tokens", [])
        corpus = [item or ["空"] for item in tokens]
        bm25 = BM25Okapi(corpus) if corpus else None
        self._chunks = chunks
        self._tokens = tokens
        self._bm25 = bm25
        self._rebuild_neighbors()
        self._loaded = True

    def reload(self) -> int:
        """强制从磁盘重读索引并整体替换内存状态。

        本实例加载过之后 `_loaded=True`，普通加载路径不会再读文件；重建成功后
        不强制重载就会一直用旧索引。整个替换过程持锁，检索线程不会看到半新半旧的状态。

        Returns:
            重载后的文档数。

        Raises:
            VectorUnavailableError: 索引文件不存在或内容损坏。
        """
        with self._lock:
            self._load()
            return len(self._chunks)

    def ensure_loaded(self) -> None:
        """确保索引已加载（懒加载，失败时抛异常）。"""
        if self._loaded:
            return
        with self._lock:
            if not self._loaded:
                self._load()

    # --- 端口实现 ---
    def search(self, query: str, top_k: int) -> list[DocumentHit]:
        """按 BM25 分数召回文本块。

        Args:
            query: 查询文本。
            top_k: 召回条数上限。

        Returns:
            命中列表（retriever=bm25，仅保留分数大于 0 的项）。

        Raises:
            VectorUnavailableError: 索引不可用。
        """
        with self._lock:
            self.ensure_loaded()
            if not self._chunks or self._bm25 is None:
                return []
            tokens = tokenize(query)
            if not tokens:
                return []
            scores = self._bm25.get_scores(tokens)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            hits: list[DocumentHit] = []
            for index in order[: max(1, top_k)]:
                score = float(scores[index])
                if score <= 0:
                    continue
                hits.append(
                    DocumentHit(
                        chunk=self._chunks[index],
                        score=score,
                        retriever="bm25",
                        bm25_score=score,
                    )
                )
            return hits

    def count(self) -> int:
        """返回索引内文档数。

        Returns:
            文档数量；索引不可读时返回 0。
        """
        with self._lock:
            try:
                self.ensure_loaded()
            except Exception:
                return 0
            return len(self._chunks)

    def _rebuild_neighbors(self) -> None:
        """按阅读序（来源、页码、块序号）建立前后邻块表。"""

        def sort_key(chunk: DocumentChunk) -> tuple:
            tail = chunk.chunk_id.rsplit("-", 2)
            page = int(tail[-2]) if len(tail) == 3 and tail[-2].isdigit() else 0
            seq = int(tail[-1]) if len(tail) == 3 and tail[-1].isdigit() else 0
            return (chunk.source, page, seq, chunk.chunk_id)

        ordered = sorted(self._chunks, key=sort_key)
        neighbors: dict[str, list[DocumentChunk]] = {}
        for index, chunk in enumerate(ordered):
            pair: list[DocumentChunk] = []
            if index > 0 and ordered[index - 1].source == chunk.source:
                pair.append(ordered[index - 1])
            if index + 1 < len(ordered) and ordered[index + 1].source == chunk.source:
                pair.append(ordered[index + 1])
            neighbors[chunk.chunk_id] = pair
        self._neighbors = neighbors

    def neighbors(self, chunk_id: str) -> list[DocumentChunk]:
        """返回同来源阅读序上前后相邻的文本块（small-to-big 用）。

        Args:
            chunk_id: 中心块 ID。

        Returns:
            相邻块列表（前一块、后一块，可能缺一个或为空）。

        Raises:
            VectorUnavailableError: 索引文件缺失或损坏（由 ensure_loaded 抛出）。
        """
        with self._lock:
            self.ensure_loaded()
            return list(self._neighbors.get(chunk_id, []))

    def clear(self) -> None:
        """清空内存状态并删除索引文件。"""
        with self._lock:
            self._chunks = []
            self._tokens = []
            self._bm25 = None
            self._neighbors = {}
            self._loaded = True
            if self._path.exists():
                self._path.unlink()
