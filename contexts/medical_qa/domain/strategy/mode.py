"""问答模式：显式选择数据源与执行策略。

职责：
- 定义 `Mode` 枚举（auto / rag / graph / hybrid / agent）与解析函数。
- 提供模式的中文标签，供接口层与日志使用。
- 不做任何检索、生成或路由判断——那是执行器与用例层的职责。

主要定义：
- 枚举：Mode。
- 常量：EXPLICIT_MODES / MODE_LABELS_CN。
- 函数：parse_mode。

约束：本模块只依赖标准库，禁止 import fastapi / neo4j / pymilvus / openai。
"""

from __future__ import annotations

from enum import Enum


class Mode(str, Enum):
    """一次提问的执行模式。

    Attributes:
        AUTO: 由意图分类自动路由，等价于引入模式之前的行为。
        RAG: 只走文献检索，不触碰知识图谱。
        GRAPH: 只走知识图谱（模板查询 + NL2Cypher 兜底）。
        HYBRID: 图谱与文献双路，两段式融合。
        AGENT: 模型自主调用工具。
    """

    AUTO = "auto"
    RAG = "rag"
    GRAPH = "graph"
    HYBRID = "hybrid"
    AGENT = "agent"


# 显式模式：调用方明确指定数据源，不受意图分类影响。
# auto 不在其中——它保留给"让服务端自己选"的调用方。
EXPLICIT_MODES: tuple[Mode, ...] = (Mode.RAG, Mode.GRAPH, Mode.HYBRID, Mode.AGENT)

MODE_LABELS_CN: dict[str, str] = {
    Mode.AUTO.value: "自动",
    Mode.RAG.value: "文献",
    Mode.GRAPH.value: "图谱",
    Mode.HYBRID.value: "双路",
    Mode.AGENT.value: "工具",
}


def parse_mode(value: str | Mode | None) -> Mode:
    """把外部输入解析为 Mode 枚举。

    大小写不敏感、允许首尾空白；None 视为 auto。

    Args:
        value: 请求参数、配置值或已是枚举的实例。

    Returns:
        对应的 Mode。

    Raises:
        ValueError: 取值不在五个模式之内。
    """
    if value is None:
        return Mode.AUTO
    if isinstance(value, Mode):
        return value
    text = str(value).strip().lower()
    try:
        return Mode(text)
    except ValueError as exc:
        allowed = "/".join(mode.value for mode in Mode)
        raise ValueError(f"unknown mode: {value!r} (allowed: {allowed})") from exc
