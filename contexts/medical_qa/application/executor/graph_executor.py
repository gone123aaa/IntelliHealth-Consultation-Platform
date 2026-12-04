"""graph 模式的执行器：把召回结果包装成 Answer。

职责：
- 调 `GraphRecall` 取图谱事实（模板优先，模型兜底，带资格与锚定校验）。
- 段状态为 ok 且有模型时做一次摘要，再统一包装成 `Answer`。
- 失败只报「图谱不可用/未能构造查询」，**绝不改走文献**——这是显式模式的语义。

主要定义：
- 类：GraphExecutor。
- 兼容导出：`GraphSegment`（= `RecallResult`，hybrid 与既有调用方仍用这个名字）。

设计要点：
- 召回链路已抽到 `application/graph_recall.py`，graph / hybrid / agent 三个调用方共用；
  这里只保留「摘要 + 包装」这一层，不再自己拼查询。
- `collect()` 只产召回结果、不做摘要；`run()` 在其上加摘要与最终 Answer。
  hybrid 需要"事实原文"去扩展检索，所以共用 `collect()` 而不是套 `run()`。
"""

from __future__ import annotations

import logging
import time

from contexts.medical_qa.application.executor.base import ExecContext, LinkerLike
from contexts.medical_qa.application.graph_recall import (
    ANCHOR_FAILED_TEXT,
    FAILED_TEXT,
    GATE_BLOCKED_TEXT,
    INSUFFICIENT_TEXT,
    NL2CYPHER_FAILED_TEXT,
    GraphRecall,
    PlannerLike,
    RecallResult,
    SegmenterLike,
)
from contexts.medical_qa.domain.graph.summarize import should_summarize, summarize_or_truncate
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.guardrail.fact_guardrail import FactGuardrail
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.model import Answer, AnswerStatus, Route
from contexts.medical_qa.domain.ports import GraphInspectorPort, GraphPort, LLMPort

# 兼容名：这层改造前叫 GraphSegment，hybrid 执行器与既有调用方仍按此名引用
GraphSegment = RecallResult

logger = logging.getLogger(__name__)

__all__ = [
    "ANCHOR_FAILED_TEXT",
    "FAILED_TEXT",
    "GATE_BLOCKED_TEXT",
    "GraphExecutor",
    "GraphSegment",
    "INSUFFICIENT_TEXT",
    "NL2CYPHER_FAILED_TEXT",
    "PlannerLike",
    "RecallResult",
    "SegmenterLike",
]


class GraphExecutor:
    """只走知识图谱的执行器。

    Attributes:
        _recall: 召回链路（可与其他调用方共用同一个实例）。
        _llm: 大模型端口，仅用于长文摘要。
        _allow_nl2cypher: 是否允许生成式兜底（graph 与 hybrid 各有一份配置）。
    """

    def __init__(
        self,
        linker: LinkerLike | None = None,
        classifier: IntentClassifier | None = None,
        graph: GraphPort | None = None,
        *,
        inspector: GraphInspectorPort | None = None,
        nl2cypher: PlannerLike | None = None,
        llm: LLMPort | None = None,
        limit: int = 20,
        max_hops: int = 4,
        allow_nl2cypher: bool = True,
        max_retry: int = 1,
        gate_mode: int = 1,
        recall: GraphRecall | None = None,
    ) -> None:
        """装配执行器依赖。

        Args:
            linker: 实体链接器（不传 `recall` 时用于自建召回）。
            classifier: 意图分类器（同上）。
            graph: 图谱端口（同上）。
            inspector: 结构自省端口，None 表示不做 schema 白名单与 EXPLAIN 预演。
            nl2cypher: 生成器，None 表示没有兜底能力。
            llm: 大模型端口，仅用于摘要。
            limit: 单跳查询行数上限。
            max_hops: 规则跳数上限。
            allow_nl2cypher: 是否启用兜底；最终还要看生成器是否存在。
            max_retry: 生成失败后的重试次数，内部会夹到 0~1。
            gate_mode: 资格门槛模式，0 关 / 1 影子 / 2 开；默认影子，先观察再拦。
            recall: 已装配好的召回链路；传了就不再自建（容器里三个调用方共用一个实例）。

        Raises:
            ValueError: 既没传 `recall`，也没给够自建所需的 graph 端口。
        """
        if recall is None:
            if graph is None:
                raise ValueError("GraphExecutor 需要 recall= 或显式传入 graph=")
            recall = GraphRecall(
                graph,
                linker=linker,
                classifier=classifier,
                inspector=inspector,
                planner=nl2cypher,
                limit=limit,
                max_hops=max_hops,
                max_retry=max_retry,
                gate_mode=gate_mode,
            )
        self._recall = recall
        self._llm = llm
        self._allow_nl2cypher = allow_nl2cypher
        self._guardrail = FactGuardrail(llm)

    def apply_overrides(self, *, gate_mode: int | None = None) -> None:
        """在线更新资格门槛模式（管理端配置热改）。

        Args:
            gate_mode: 0 关 / 1 影子 / 2 开；None 表示不改。
        """
        self._recall.apply_overrides(gate_mode=gate_mode)

    # --- 对外 ---
    def run(self, ctx: ExecContext) -> Answer:
        """执行一次图谱问答（图谱段 + 可选摘要 + 统一包装）。

        Args:
            ctx: 执行上下文（文本已通过安全与寒暄拦截）。

        Returns:
            只含图谱证据的 Answer；失败时返回 error / insufficient。
        """
        segment = self.collect(ctx)
        text = segment.text
        notes = list(segment.notes)
        timings = dict(segment.timings)
        if segment.status is AnswerStatus.OK and self._llm is not None:
            source = text
            started = time.perf_counter()
            text = summarize_or_truncate(self._llm, ctx.text, text)
            compose_ms = _ms(started)
            if compose_ms > 0:
                timings["compose"] = compose_ms
            if should_summarize(source):
                # 摘要图谱/agent 里唯一的自由改写：过一遍事实护栏，只加提示不阻断
                verdict = self._guardrail.check(text, source)
                if verdict.note:
                    notes.append(verdict.note)

        return Answer(
            text=text,
            status=segment.status,
            intent=segment.intent,
            route=Route.GRAPH,
            evidence=segment.evidence,
            disclaimer=DISCLAIMER,
            degraded=segment.failed,
            mode=ctx.mode.value,
            timings=timings,
            notes=tuple(notes),
            graph_path=segment.path,
            gate=segment.gate,
            cypher=segment.cypher,
        )

    def collect(self, ctx: ExecContext) -> GraphSegment:
        """只收集图谱段，不摘要、不包装 Answer。

        Args:
            ctx: 执行上下文。

        Returns:
            图谱段；失败时 `failed=True` 且 text 为错误文案。
        """
        if ctx.page is not None and ctx.previous_cypher:
            paged = self._recall.page_saved(
                ctx.previous_cypher, ctx.page, history=ctx.history
            )
            if paged is not None:
                return paged
            logger.info("paging not reusable, falling back to normal recall")
        return self._recall.recall(ctx, allow_nl2cypher=self._allow_nl2cypher)


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: perf_counter 起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)
