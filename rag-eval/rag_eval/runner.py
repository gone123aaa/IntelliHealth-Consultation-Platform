"""评测执行器：逐题调用适配器并汇总指标。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence

from rag_eval.adapters.base import RetrieverAdapter
from rag_eval.metrics import (
    macro_mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.models import GoldenItem, GoldenSet, QuestionResult


@dataclass
class EvalResult:
    """一次完整评测的结果。

    Attributes:
        generated_at: 生成时间（ISO 字符串）。
        adapter_info: 适配器描述 / 配置快照。
        variant: 评测变体。
        ks: 统计的 K 值列表。
        top_k: 每题实际取回的条数。
        golden: 黄金集。
        results: 逐题结果。
        overall: 总体指标。
        by_category: 按题型分组指标。
        by_topic: 按主题分组指标。
        no_answer: 无答案题统计。
        elapsed_s: 总耗时（秒）。
    """

    generated_at: str
    adapter_info: dict[str, Any]
    variant: str
    ks: tuple[int, ...]
    top_k: int
    golden: GoldenSet
    results: list[QuestionResult]
    overall: dict[str, Any] = field(default_factory=dict)
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_topic: dict[str, dict[str, Any]] = field(default_factory=dict)
    no_answer: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _evaluate_item(item: GoldenItem, hits: list, ks: Sequence[int], elapsed_ms: float, error: str | None) -> QuestionResult:
    retrieved_ids = [hit.chunk_id for hit in hits]
    if not item.answerable:
        return QuestionResult(
            item=item,
            hits=list(hits),
            metrics={
                "hit_count": float(len(hits)),
                "any_hit": 1.0 if hits else 0.0,
            },
            ranks={},
            missing_ids=[],
            elapsed_ms=elapsed_ms,
            error=error,
        )

    relevant = item.relevant_chunk_ids
    metrics: dict[str, float | None] = {}
    for k in ks:
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant, k)
    metrics["mrr"] = reciprocal_rank(retrieved_ids, relevant)
    ranks: dict[str, int | None] = {}
    for chunk_id in relevant:
        ranks[chunk_id] = retrieved_ids.index(chunk_id) + 1 if chunk_id in retrieved_ids else None
    missing = [chunk_id for chunk_id, rank in ranks.items() if rank is None]
    return QuestionResult(
        item=item,
        hits=list(hits),
        metrics=metrics,
        ranks=ranks,
        missing_ids=missing,
        elapsed_ms=elapsed_ms,
        error=error,
    )


def _aggregate(results: Sequence[QuestionResult], ks: Sequence[int]) -> dict[str, Any]:
    answerable = [row for row in results if row.item.answerable]
    stats: dict[str, Any] = {
        "count": len(answerable),
        "unanswerable": len(results) - len(answerable),
        "errors": sum(1 for row in results if row.error),
    }
    for k in ks:
        stats[f"recall@{k}"] = macro_mean([row.metrics.get(f"recall@{k}") for row in answerable])
        stats[f"precision@{k}"] = macro_mean([row.metrics.get(f"precision@{k}") for row in answerable])
        stats[f"ndcg@{k}"] = macro_mean([row.metrics.get(f"ndcg@{k}") for row in answerable])
    stats["mrr"] = macro_mean([row.metrics.get("mrr") for row in answerable])
    total_relevant = sum(len(row.item.relevant_chunk_ids) for row in answerable)
    for k in ks:
        total_hits = 0
        for row in answerable:
            retrieved = [hit.chunk_id for hit in row.hits[:k]]
            total_hits += len(set(retrieved) & set(row.item.relevant_chunk_ids))
        stats[f"micro_recall@{k}"] = (total_hits / total_relevant) if total_relevant else None
    return stats


def run_evaluation(
    golden: GoldenSet,
    adapter: RetrieverAdapter,
    variant: str = "default",
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    top_k: int | None = None,
    progress: Callable[[int, int, QuestionResult], None] | None = None,
) -> EvalResult:
    """执行一次完整评测。

    Args:
        golden: 黄金测试集。
        adapter: 检索适配器。
        variant: 适配器变体。
        ks: 统计的 K 值列表（按升序去重）。
        top_k: 每题取回条数；None 时取 max(ks)。
        progress: 逐题回调 `(当前序号, 总数, 逐题结果)`，用于命令行打印进度。

    Returns:
        EvalResult。
    """
    ks_sorted = tuple(sorted(set(int(k) for k in ks if int(k) > 0)))
    if not ks_sorted:
        raise ValueError("ks 至少需要一个正整数")
    final_top_k = int(top_k or max(ks_sorted))
    started = time.perf_counter()
    results: list[QuestionResult] = []
    for index, item in enumerate(golden.items, start=1):
        t0 = time.perf_counter()
        hits: list = []
        error: str | None = None
        try:
            raw_hits = adapter.retrieve(item, final_top_k, variant)
            hits = list(raw_hits)[:final_top_k]
        except Exception as exc:  # 适配器失败记录到题目上，不让整轮评测中断
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        row = _evaluate_item(item, hits, ks_sorted, elapsed_ms, error)
        results.append(row)
        if progress is not None:
            progress(index, len(golden.items), row)

    by_category: dict[str, dict[str, Any]] = {}
    by_topic: dict[str, dict[str, Any]] = {}
    for key_field, bucket in (("category", by_category), ("topic", by_topic)):
        groups: dict[str, list[QuestionResult]] = {}
        for row in results:
            name = getattr(row.item, key_field) or "未分类"
            groups.setdefault(name, []).append(row)
        for name, group in groups.items():
            bucket[name] = _aggregate(group, ks_sorted)

    unanswerable = [row for row in results if not row.item.answerable]
    no_answer = {
        "count": len(unanswerable),
        "with_hits": sum(1 for row in unanswerable if row.hits),
        "hit_rate": (sum(1 for row in unanswerable if row.hits) / len(unanswerable)) if unanswerable else None,
        "mean_hits": (sum(len(row.hits) for row in unanswerable) / len(unanswerable)) if unanswerable else None,
    }
    return EvalResult(
        generated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        adapter_info=adapter.describe(),
        variant=variant,
        ks=ks_sorted,
        top_k=final_top_k,
        golden=golden,
        results=results,
        overall=_aggregate(results, ks_sorted),
        by_category=by_category,
        by_topic=by_topic,
        no_answer=no_answer,
        elapsed_s=time.perf_counter() - started,
    )
