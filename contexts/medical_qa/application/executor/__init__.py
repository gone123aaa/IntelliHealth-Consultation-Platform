"""执行器包：四模式的具体执行实现。

职责：
- 导出统一契约（ExecContext / Budget / Executor）与注册表构造函数。
- 各模式的实现文件（graph / hybrid / agent）在后续阶段加入。

主要定义：
- 见 base、registry 与 rag_executor。
"""

from contexts.medical_qa.application.executor.base import (
    Budget,
    ExecContext,
    Executor,
    LegacyExecutor,
    UnavailableExecutor,
)
from contexts.medical_qa.application.executor.graph_executor import GraphExecutor, GraphSegment
from contexts.medical_qa.application.executor.hybrid_executor import HybridExecutor
from contexts.medical_qa.application.executor.rag_executor import RagExecutor
from contexts.medical_qa.application.executor.registry import build_executors

__all__ = [
    "Budget",
    "ExecContext",
    "Executor",
    "GraphExecutor",
    "GraphSegment",
    "HybridExecutor",
    "LegacyExecutor",
    "RagExecutor",
    "UnavailableExecutor",
    "build_executors",
]
