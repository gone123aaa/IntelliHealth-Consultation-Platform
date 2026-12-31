"""检索指标计算（纯函数，无外部依赖）。

所有函数把 `retrieved` 按列表顺序视为排名（第 1 个就是 rank 1，第 K 条就是前 K 条）；
重复 ID 不会二次计分，但会按原位置占位；`relevant` 是标准相关 Chunk ID 集合。
"""

from __future__ import annotations

import math
from typing import Sequence


def top_ids(retrieved: Sequence[str], k: int) -> list[str]:
    """取前 K 个位置上的命中 ID（保持原排名位置）。

    Args:
        retrieved: 按排名排列的命中 ID。
        k: 截断位置。

    Returns:
        前 K 个 ID；k <= 0 时为空。
    """
    if k <= 0:
        return []
    return list(retrieved[:k])


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """计算 Recall@K：前 K 个命中覆盖了多少标准相关块。

    Args:
        retrieved: 按排名排列的命中 ID。
        relevant: 标准相关 Chunk ID。
        k: 截断位置。

    Returns:
        0~1 的小数；标准集合为空或 k <= 0 时返回 0.0。
    """
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    hits = len(set(top_ids(retrieved, k)) & rel)
    return hits / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """计算 Precision@K：前 K 个命中里相关块的比例（分母固定为 K）。

    Args:
        retrieved: 按排名排列的命中 ID。
        relevant: 标准相关 Chunk ID。
        k: 截断位置。

    Returns:
        0~1 的小数；k <= 0 时返回 0.0。
    """
    if k <= 0:
        return 0.0
    rel = set(relevant)
    hits = len(set(top_ids(retrieved, k)) & rel)
    return hits / k


def first_relevant_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> int | None:
    """返回第一个相关结果的排名（从 1 开始）。

    Args:
        retrieved: 按排名排列的命中 ID。
        relevant: 标准相关 Chunk ID。

    Returns:
        排名；没有相关结果时返回 None。
    """
    rel = set(relevant)
    if not rel:
        return None
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in rel:
            return rank
    return None


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """计算单题的倒数排名（MRR 的分项）。

    Args:
        retrieved: 按排名排列的命中 ID。
        relevant: 标准相关 Chunk ID。

    Returns:
        1/rank；无相关结果时为 0.0。
    """
    rank = first_relevant_rank(retrieved, relevant)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """计算二值相关性的 NDCG@K。

    相关块记 1、不相关记 0，折损为 1/log2(rank+1)。

    Args:
        retrieved: 按排名排列的命中 ID。
        relevant: 标准相关 Chunk ID。
        k: 截断位置。

    Returns:
        0~1 的小数；标准集合为空或 k <= 0 时返回 0.0。
    """
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    top = top_ids(retrieved, k)
    dcg = 0.0
    counted: set[str] = set()
    for rank, chunk_id in enumerate(top, start=1):
        if chunk_id in rel and chunk_id not in counted:
            counted.add(chunk_id)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


def macro_mean(values: Sequence[float | None]) -> float | None:
    """求算术平均（忽略 None）。

    Args:
        values: 数值列表。

    Returns:
        平均值；没有有效数值时返回 None。
    """
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)
