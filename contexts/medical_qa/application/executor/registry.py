"""执行器注册表：模式 → 执行器的映射。

职责：
- 把五个模式映射到具体执行器，供用例层按模式分发。
- 依赖缺失时映射到 `UnavailableExecutor`，绝不退化为别的模式。
- 尚未实现的模式暂时复用 `LegacyExecutor`（P0–P4 逐步替换）。

主要定义：
- 函数：build_executors。
"""

from __future__ import annotations

from typing import Callable

from contexts.medical_qa.application.executor.base import (
    Executor,
    LegacyExecutor,
    UnavailableExecutor,
)
from contexts.medical_qa.application.executor.rag_executor import RagExecutor, RagLike
from contexts.medical_qa.domain.model import Answer
from contexts.medical_qa.domain.strategy.mode import EXPLICIT_MODES, Mode


def build_executors(
    run: Callable[[str], Answer],
    *,
    rag: RagLike | None = None,
    graph: Executor | None = None,
    hybrid: Executor | None = None,
    agent: Executor | None = None,
) -> dict[Mode, Executor]:
    """构造模式到执行器的映射。

    Args:
        run: 既有的问答主流程，供尚未实现的模式复用。
        rag: 开放式问答用例；为 None 时 rag 模式返回明确的不可用提示。
        graph: 图谱执行器；为 None 时 graph 模式暂用过渡执行器。
        hybrid: 双路执行器；为 None 时 hybrid 模式暂用过渡执行器。
        agent: 工具调用执行器；为 None 时 agent 模式暂用过渡执行器。

    Returns:
        显式模式（不含 auto）到执行器的字典。
    """
    legacy = LegacyExecutor(run)
    executors: dict[Mode, Executor] = {}
    executors[Mode.RAG] = RagExecutor(rag) if rag is not None else UnavailableExecutor("文献检索未装配")
    executors[Mode.GRAPH] = graph if graph is not None else legacy
    executors[Mode.HYBRID] = hybrid if hybrid is not None else legacy
    executors[Mode.AGENT] = agent if agent is not None else legacy
    return executors
