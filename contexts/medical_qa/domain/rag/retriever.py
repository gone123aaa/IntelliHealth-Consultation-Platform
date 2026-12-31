"""文献检索：dense 阈值把关 + BM25 重排过线候选；BM25 仍负责向量路故障兜底。

职责：
- 用向量相似度召回文献，低于阈值的片段直接丢弃——「不相关」比「凑满 top-k」重要。
- 过线候选可再按 RRF(dense 排名 + BM25 排名) 重排（`lexical_rerank`）：阈值仍由 dense
  绝对分数把关，BM25 只调整过线候选的顺序，**不引入新候选**，所以无答案题行为不变。
- 向量路故障时退回 BM25 关键词检索，并把「哪一路挂了」作为结果的一部分返回，
  上层据此写 `notes`、置 `degraded`。
- 两路都失败时 `search()` 抛 `VectorUnavailableError`：**服务故障不等于没有资料**，
  必须在返回给用户的结论上区分开（需求 12.2）。

设计取舍：
- 2026-12-03 起正常路径只走 dense + 阈值，不再整体做无阈值 RRF 融合：RRF 分数是排名
  倒数之和，不表示相关性，设不了阈值。
- 2026-12-31 依黄金集 v1.1 对照实验（`rag-eval/experiments/hybrid_ab.py`）：对过线候选
  做过线内 RRF 重排（`rrf_gated@0.60`）使 Recall@6 80.4%→90.6%、无答案题误召回不变，
  故增加 `lexical_rerank` 开关（默认开）；BM25 失败时静默保持 dense 原顺序。
- 阈值是语料相关的绝对分，换语料/换模型要重测（0.60 为黄金集 v1.1 实测值）。

主要定义：
- 数据类：RetrievalResult。
- 函数：rrf_fuse（离线对比与历史测试用）、degradation_notes、
  retrieve_detailed（兼容旧检索器的取报告入口）。
- 类：HybridRetriever（在线检索入口）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Sequence

from contexts.medical_qa.domain.errors import DomainError, VectorUnavailableError
from contexts.medical_qa.domain.model import DocumentHit
from contexts.medical_qa.domain.ports import EmbeddingPort, LexicalPort, VectorPort

logger = logging.getLogger(__name__)

# 通路名 → 用户可见名称
_CHANNEL_LABEL = {"dense": "向量检索", "sparse": "关键词检索"}


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """一次检索的结果与故障信息。

    Attributes:
        hits: 召回结果。
        failed: 失败的通路名（`dense` / `sparse`），空表示两路都正常。
    """

    hits: tuple[DocumentHit, ...] = ()
    failed: tuple[str, ...] = ()

    @property
    def degraded(self) -> bool:
        """判断是否有一路检索失败可用。

        Returns:
            True 表示至少一路失败（无论是否仍有结果）。
        """
        return bool(self.failed)

    @property
    def unavailable(self) -> bool:
        """判断检索是否整体不可用。

        Returns:
            True 表示两路都失败——此时不应对外说「没有找到资料」。
        """
        return len(self.failed) >= 2


def degradation_notes(failed: Sequence[str]) -> list[str]:
    """把失败通路翻译成用户可读的说明。

    Args:
        failed: 失败的通路名。

    Returns:
        说明文案列表；无失败时为空列表。
    """
    names = set(failed)
    if not names:
        return []
    if len(names) >= 2:
        return ["向量检索与关键词检索均不可用"]
    channel = next(iter(names))
    other = _CHANNEL_LABEL["sparse" if channel == "dense" else "dense"]
    return [f"{_CHANNEL_LABEL.get(channel, channel)}不可用，已降级为{other}"]


def retrieve_detailed(retriever: object, query: str, *, top_k: int | None = None) -> RetrievalResult:
    """取带故障信息的检索结果，兼容只实现 `search` 的检索器。

    测试与第三方实现可能只提供 `search`；那种情况下按「未降级」处理。

    Args:
        retriever: 具备 `retrieve` 或 `search` 的检索器。
        query: 检索文本。
        top_k: 覆盖默认返回条数。

    Returns:
        检索结果与故障信息。

    Raises:
        DomainError: 检索器只实现 `search` 且该调用失败。
    """
    detailed = getattr(retriever, "retrieve", None)
    if callable(detailed):
        return detailed(query, top_k=top_k)
    return RetrievalResult(hits=tuple(retriever.search(query, top_k=top_k)))


def rrf_fuse(
    ranked_lists: Sequence[Sequence[DocumentHit]],
    *,
    k: int = 60,
    top_k: int = 6,
) -> list[DocumentHit]:
    """按 chunk_id 融合多路召回。

    融合分数为各榜单 ``1 / (k + rank)`` 之和；同一块保留 dense/bm25 原始分数。

    在线阈值把关不使用它（RRF 分数无法充当相关性阈值）；在线重排见
    `HybridRetriever._rerank_with_lexical`，它只重排过线候选，不引入新候选。
    保留它是为了离线对比（dense 单路 vs 双路融合）和历史测试。

    Args:
        ranked_lists: 多路召回结果，每路已按相关性降序。
        k: RRF 平滑常数，默认 60。
        top_k: 融合后保留的条数。

    Returns:
        按融合分数降序排列的命中列表，retriever 标记为 fused。
    """
    merged: dict[str, DocumentHit] = {}
    scores: dict[str, float] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in merged:
                merged[chunk_id] = hit
            else:
                current = merged[chunk_id]
                merged[chunk_id] = replace(
                    current,
                    dense_score=current.dense_score if current.dense_score is not None else hit.dense_score,
                    bm25_score=current.bm25_score if current.bm25_score is not None else hit.bm25_score,
                )

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[: max(1, top_k)]
    result: list[DocumentHit] = []
    for chunk_id, score in ordered:
        hit = merged[chunk_id]
        result.append(
            replace(
                hit,
                score=score,
                retriever="fused",
            )
        )
    return result


def _relevance(hit: DocumentHit) -> float:
    """取用于阈值判断的相似度分数。

    向量检索端口通常填 `dense_score`；测试替身或旧实现只填 `score`，那时以 `score` 为准。

    Args:
        hit: 一条召回结果。

    Returns:
        相似度分数，缺失时为 0。
    """
    if hit.dense_score is not None:
        return float(hit.dense_score)
    return float(hit.score)


class HybridRetriever:
    """在线检索：dense 阈值把关 + BM25 重排过线候选；BM25 兼故障兜底。

    Attributes:
        _embedder: 文本向量化端口。
        _vector: 向量检索端口。
        _lexical: BM25 检索端口（故障兜底 + 过线重排）。
        _recall: 单路召回条数。
        _rrf_k: RRF 平滑常数（过线重排与离线实验共用）。
        _final: 最终返回条数。
        _min_score: 相似度阈值，低于它的片段直接丢弃。
        _lexical_rerank: 是否对过线候选按 RRF 重排。
    """

    def __init__(
        self,
        embedder: EmbeddingPort,
        vector: VectorPort,
        lexical: LexicalPort,
        *,
        recall_top_k: int = 20,
        rrf_k: int = 60,
        final_top_k: int = 6,
        min_score: float = 0.55,
        lexical_rerank: bool = True,
    ) -> None:
        """初始化检索器。

        Args:
            embedder: 文本向量化端口。
            vector: 向量检索端口。
            lexical: BM25 检索端口。
            recall_top_k: 单路召回条数。
            rrf_k: RRF 平滑常数。
            final_top_k: 最终返回条数。
            min_score: 相似度阈值。
            lexical_rerank: 过线候选是否用 BM25 排名做 RRF 重排（默认开）。
        """
        self._embedder = embedder
        self._vector = vector
        self._lexical = lexical
        self._recall = recall_top_k
        self._rrf_k = rrf_k
        self._final = final_top_k
        self._min_score = float(min_score)
        self._lexical_rerank = bool(lexical_rerank)

    def apply_overrides(self, *, min_score: float | None = None) -> None:
        """在线调整阈值（管理页配置热改）。

        Args:
            min_score: 新的相似度阈值；None 表示不改。
        """
        if min_score is not None:
            self._min_score = float(min_score)

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        """执行检索，并报告失败的通路。

        Args:
            query: 检索文本（用户问题）。
            top_k: 覆盖默认的最终返回条数。

        Returns:
            命中列表与失败通路；向量路故障时退回关键词检索。
        """
        final = top_k or self._final
        try:
            vector = self._embedder.embed_query(query)
            dense = self._vector.search(vector, self._recall)
        except DomainError as exc:
            logger.warning("dense retrieval unavailable, falling back to bm25: %s", exc.code)
            return self._fallback_to_lexical(query, final)

        kept = [hit for hit in dense if _relevance(hit) >= self._min_score]
        if len(kept) < len(dense):
            logger.info(
                "retrieval filtered %d/%d chunks below %.2f", len(dense) - len(kept), len(dense), self._min_score
            )
        if self._lexical_rerank and kept:
            kept = self._rerank_with_lexical(query, dense, kept)
        return RetrievalResult(hits=tuple(replace(hit, retriever="dense") for hit in kept[:final]))

    def _rerank_with_lexical(
        self, query: str, dense: Sequence[DocumentHit], kept: list[DocumentHit]
    ) -> list[DocumentHit]:
        """对通过阈值的候选按 RRF(dense 排名 + BM25 排名) 重排。

        只重排 `kept`（已过 dense 阈值），**不引入 BM25 新候选**，因此「有没有资料」
        仍由 dense 绝对分决定。BM25 不可用时保持 dense 原顺序，不影响回答。

        Args:
            query: 检索文本。
            dense: dense 原始召回列表（用于取原始排名）。
            kept: 通过阈值的候选。

        Returns:
            重排后的候选列表。
        """
        try:
            sparse = self._lexical.search(query, self._recall)
        except DomainError as exc:
            logger.warning("lexical rerank skipped (bm25 unavailable): %s", exc.code)
            return kept
        if not sparse:
            return kept
        dense_rank = {hit.chunk.chunk_id: rank for rank, hit in enumerate(dense, start=1)}
        bm25_rank = {hit.chunk.chunk_id: rank for rank, hit in enumerate(sparse, start=1)}
        fallback_rank = len(dense) + 1

        def sort_key(hit: DocumentHit) -> tuple[float, int]:
            chunk_id = hit.chunk.chunk_id
            rank = dense_rank.get(chunk_id, fallback_rank)
            score = 1.0 / (self._rrf_k + rank)
            if chunk_id in bm25_rank:
                score += 1.0 / (self._rrf_k + bm25_rank[chunk_id])
            return (-score, rank)

        return sorted(kept, key=sort_key)

    def _fallback_to_lexical(self, query: str, final: int) -> RetrievalResult:
        """向量路故障时的关键词兜底。

        Args:
            query: 检索文本。
            final: 返回条数。

        Returns:
            以 BM25 结果填充的 `RetrievalResult`；关键词路也失败时标记为整体不可用。
        """
        try:
            sparse = self._lexical.search(query, self._recall)
        except DomainError as exc:
            logger.warning("sparse retrieval also failed: %s", exc.code)
            return RetrievalResult(hits=(), failed=("dense", "sparse"))
        return RetrievalResult(
            hits=tuple(replace(hit, retriever="bm25") for hit in sparse[:final]),
            failed=("dense",),
        )

    def search(self, query: str, *, top_k: int | None = None) -> list[DocumentHit]:
        """执行检索（只要结果）。

        Args:
            query: 检索文本（用户问题）。
            top_k: 覆盖默认的最终返回条数。

        Returns:
            通过阈值过滤的命中列表。

        Raises:
            VectorUnavailableError: 向量路与兜底的关键词路都失败——这是服务故障，
                不能当成「没有资料」。
        """
        result = self.retrieve(query, top_k=top_k)
        if result.unavailable:
            raise VectorUnavailableError("all retrieval channels failed")
        return list(result.hits)

