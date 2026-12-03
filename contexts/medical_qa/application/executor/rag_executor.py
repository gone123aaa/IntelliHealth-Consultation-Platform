"""rag 模式的执行器：纯文献检索。

职责：
- 把开放式问答用例包装成执行器，接入模式分发。
- 明确**不做**实体链接、不碰知识图谱，从而与图谱故障完全隔离。
- 保留检索与生成的阶段耗时，写入 `timings`。

主要定义：
- 协议：RagLike。
- 类：RagExecutor。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.domain.model import Answer


class RagLike(Protocol):
    """开放式问答用例的结构化协议，便于测试注入假实现。"""

    def answer(self, question: str) -> Answer:
        """回答一个开放式问题。

        Args:
            question: 用户原始问题。

        Returns:
            带证据与免责声明的 Answer。
        """
        ...


class RagExecutor:
    """只走文献检索的执行器。

    与 auto 模式下"开放式问题走 RAG"的区别：这里连实体链接都跳过，
    因此 Neo4j 不可用也不影响本模式——这是四模式里第一个真实的故障隔离收益。

    Attributes:
        _rag: 开放式问答用例。
    """

    def __init__(self, rag: RagLike) -> None:
        """保存开放式问答用例。

        Args:
            rag: 实现 `answer(question)` 的用例。
        """
        self._rag = rag

    def run(self, ctx: ExecContext) -> Answer:
        """执行一次纯文献问答。

        Args:
            ctx: 执行上下文。

        Returns:
            沿用用例产出的 Answer，仅补上模式标记与路由。
        """
        answer = self._rag.answer(ctx.text, history=ctx.history)
        return replace(answer, mode=ctx.mode.value)
