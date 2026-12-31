"""评测核心数据结构：命中、题目、题目集与逐题结果。

所有结构都是纯数据，不依赖任何 RAG 框架或 SDK。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class Hit:
    """一条检索命中。

    Attributes:
        chunk_id: 被检索系统命中的文本块 ID，必须与黄金集里的 ID 同一套命名。
        rank: 排名（从 1 开始）。
        score: 检索系统给出的分数，可为 None。
        text: 命中文本（截断后的摘要或全文），可为空。
        source: 来源文件/文档标识，可为 None。
        page: 页码，可为 None。
        title: 文档标题，可为 None。
    """

    chunk_id: str
    rank: int = 0
    score: float | None = None
    text: str = ""
    source: str | None = None
    page: int | None = None
    title: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenItem:
    """一道测试题。

    Attributes:
        id: 题号，全数据集唯一。
        question: 用户问题原文。
        relevant_chunk_ids: 标准相关 Chunk ID 集合；无答案题为空。
        answerable: 是否可答（知识库有依据）。无答案题不参与 Recall 分母。
        category: 问题类型（简单事实 / 语义改写 / 多条件 / 无答案 …）。
        topic: 所属主题或文献。
        reference: 参考答案（可选，供以后做 Context Recall）。
        note: 标注备注。
    """

    id: str
    question: str
    relevant_chunk_ids: tuple[str, ...] = ()
    answerable: bool = True
    category: str = "未分类"
    topic: str = "未分类"
    reference: str = ""
    note: str = ""


@dataclass(frozen=True, slots=True)
class GoldenSet:
    """一份黄金测试集。

    Attributes:
        dataset_version: 数据集版本号。
        items: 题目列表。
        note: 数据集说明。
        corpus_fingerprint: 标注时对应的语料指纹（集合名、块数、切块参数、构建时间等）。
    """

    dataset_version: str
    items: tuple[GoldenItem, ...]
    note: str = ""
    corpus_fingerprint: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QuestionResult:
    """一道题的评测结果。

    Attributes:
        item: 原题。
        hits: 实际检索结果（已按 top_k 截断）。
        metrics: 指标名 → 数值；无答案题只记录 hit_count / any_hit。
        ranks: 标准相关 Chunk ID → 实际排名（未命中为 None）。
        missing_ids: 在 top_k 内未命中的标准相关 Chunk ID。
        elapsed_ms: 单题检索耗时（毫秒）。
        error: 适配器报错信息；正常为 None。
    """

    item: GoldenItem
    hits: list[Hit]
    metrics: dict[str, float | None]
    ranks: dict[str, int | None]
    missing_ids: list[str]
    elapsed_ms: float
    error: str | None = None
