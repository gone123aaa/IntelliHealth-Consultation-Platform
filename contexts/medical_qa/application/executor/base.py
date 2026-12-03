"""执行器的统一契约。

职责：
- 定义四种模式共用的输入上下文 `ExecContext`、预算 `Budget` 与执行器协议 `Executor`。
- 提供 P0 阶段的过渡实现 `LegacyExecutor`，保证 `mode` 参数引入后行为与引入前完全一致。

主要定义：
- 数据类：ExecContext / Budget。
- 协议：Executor。
- 类：LegacyExecutor。

约束：执行器不得把异常穿透到用例层（DomainError 就地转成 Answer），
只有 auto 模式允许向上抛出以触发跨模式降级。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Protocol

from contexts.medical_qa.application.followup import PageRequest
from contexts.medical_qa.domain.model import Answer, AnswerStatus, Entity
from contexts.medical_qa.domain.strategy.mode import MODE_LABELS_CN, Mode


class LinkerLike(Protocol):
    """实体链接器的结构化协议，便于测试注入假实现。"""

    def link(self, text: str) -> list[Entity]:
        """识别文本中的图谱实体。

        Args:
            text: 用户问句或归一化文本。

        Returns:
            实体列表；无命中时返回空列表。
        """
        ...


@dataclass(frozen=True, slots=True)
class ExecContext:
    """一次执行的不可变输入。

    Attributes:
        text: 用户原始问题（未归一化，保留原始标点供分类器统计多问句）。
        mode: 本次执行模式，显式模式下必不为 AUTO。
        history: 同一线程里之前的对话轮次，`(role, text)`，按时间正序；单轮时为空。
        page: 翻页请求；非空表示「再列 N 个」这类追问，应复用上一轮语句。
        previous_cypher: 上一轮实际执行的语句，翻页时复用它。
    """

    text: str
    mode: Mode
    history: tuple[tuple[str, str], ...] = ()
    page: PageRequest | None = None
    previous_cypher: str | None = None


@dataclass(slots=True)
class Budget:
    """一次执行的时间与调用次数预算。

    Attributes:
        deadline: monotonic 时钟的截止时刻。
        max_graph_hops: 允许的图谱跳数上限。
        max_doc_calls: 允许的文献检索次数上限。
        max_llm_calls: 允许的大模型调用次数上限。
    """

    deadline: float
    max_graph_hops: int = 4
    max_doc_calls: int = 2
    max_llm_calls: int = 3

    @classmethod
    def after(cls, seconds: float, **kwargs: int) -> "Budget":
        """按"从现在起 N 秒"构造预算。

        Args:
            seconds: 允许消耗的秒数。
            **kwargs: 透传给其余预算字段。

        Returns:
            以当前 monotonic 时刻为基准的 Budget。
        """
        return cls(deadline=time.monotonic() + max(0.0, seconds), **kwargs)

    def remaining_s(self) -> float:
        """返回剩余秒数。

        Returns:
            剩余秒数；已超时为负数。
        """
        return self.deadline - time.monotonic()

    def expired(self) -> bool:
        """判断预算是否已耗尽。

        Returns:
            True 表示已到达或超过截止时刻。
        """
        return self.remaining_s() <= 0


class Executor(Protocol):
    """执行器协议：输入上下文，产出 Answer。"""

    def run(self, ctx: ExecContext) -> Answer:
        """执行一次问答。

        Args:
            ctx: 执行上下文。

        Returns:
            统一的 Answer；已附加免责声明与模式标记。
        """
        ...


class LegacyExecutor:
    """P0 过渡执行器：显式模式暂时复用既有的 auto 流程。

    存在的意义只有一个——让 `mode` 参数先进入契约与分发链路，
    而行为与引入之前逐字节一致，从而把"行为不变"作为后续四个执行器的回归基线。
    P1–P4 会按模式逐个替换为真实执行器。

    Attributes:
        _run: 既有的问答主流程（`QAService._answer`）。
    """

    def __init__(self, run: Callable[[str], Answer]) -> None:
        """保存被包装的主流程。

        Args:
            run: 接收原始问题、返回 Answer 的可调用对象。
        """
        self._run = run

    def run(self, ctx: ExecContext) -> Answer:
        """调用既有主流程并补上模式标记。

        Args:
            ctx: 执行上下文。

        Returns:
            与 auto 路径完全相同的 Answer，仅 `mode` 字段不同。
        """
        return replace(self._run(ctx.text), mode=ctx.mode.value)


class UnavailableExecutor:
    """模式未装配时的占位执行器。

    显式模式的语义是"只吃这一路"，所以依赖缺失时**不允许**退化为别的模式，
    必须明确告诉调用方该模式当前不可用。

    Attributes:
        _reason: 不可用原因，直接展示给用户。
    """

    def __init__(self, reason: str) -> None:
        """保存不可用原因。

        Args:
            reason: 人类可读的中文原因，例如"文献检索未装配"。
        """
        self._reason = reason

    def run(self, ctx: ExecContext) -> Answer:
        """返回一条 error 状态的回答。

        Args:
            ctx: 执行上下文。

        Returns:
            status 为 ERROR 的 Answer，notes 里带原因。
        """
        label = MODE_LABELS_CN.get(ctx.mode.value, ctx.mode.value)
        return Answer(
            text=f"当前无法使用「{label}」模式：{self._reason}。",
            status=AnswerStatus.ERROR,
            mode=ctx.mode.value,
            notes=(self._reason,),
        )
