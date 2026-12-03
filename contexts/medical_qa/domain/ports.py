"""端口定义（依赖倒置的边界）。

职责：
- 声明领域层需要的外部能力接口，基础设施层负责实现。
- 让领域层完全不感知 Neo4j / Milvus / OpenAI / Redis 等具体 SDK。

主要定义：
- EntityCatalogPort：读取图谱实体名称目录。
- GraphPort：执行只读图谱查询。
- EmbeddingPort：文本向量化。
- VectorPort：向量检索与写入。
- LexicalPort：稀疏（BM25）检索。
- LLMPort：大模型文本生成。
- CachePort：回答缓存。

约定：所有方法只接受领域值对象，禁止暴露 SDK 类型。
"""

from __future__ import annotations

from typing import Mapping, Protocol, Sequence, runtime_checkable

from contexts.medical_qa.domain.model import (
    Answer,
    DocumentChunk,
    DocumentHit,
    EntityLabel,
    GraphQuery,
    GraphResult,
    GraphSchema,
    ToolTurn,
)


@runtime_checkable
class EntityCatalogPort(Protocol):
    """图谱实体名称目录，供实体链接使用。"""

    def names(self) -> Mapping[EntityLabel, tuple[str, ...]]:
        """返回按标签分组的全量实体名称。

        Returns:
            {实体标签: 名称元组}；首次调用通常较慢，实现方应自行缓存。
        """
        ...


@runtime_checkable
class GraphPort(Protocol):
    """只读图谱查询。实现方必须校验并拒绝写操作。"""

    def execute(self, query: GraphQuery) -> GraphResult:
        """执行一条已生成的只读查询。

        Args:
            query: 领域层生成的查询计划（含参数与可选 fallback）。

        Returns:
            查询结果；主查询为空且存在 fallback 时，实现方应执行 fallback。

        Raises:
            GraphUnavailableError: 连接失败、查询超时或服务端报错。
        """
        ...

    def healthy(self) -> bool:
        """探测图谱是否可连通。

        Returns:
            True 表示一次轻量查询成功，False 表示不可用（实现方不应抛异常）。
        """
        ...


@runtime_checkable
class GraphInspectorPort(Protocol):
    """图谱结构自省与执行前预演。

    `GraphPort` 负责执行，本端口负责**执行前**的两件事：拿到结构白名单、
    让服务端先解析一次语句（不执行）。两者都可能失败，实现方需自行降级。
    """

    def schema(self) -> GraphSchema:
        """返回图谱的结构白名单（标签 / 关系 / 属性）。

        Returns:
            结构快照；实现方应做进程内缓存。

        Raises:
            GraphUnavailableError: 无法读取结构信息。
        """
        ...

    def explain(self, query: GraphQuery) -> None:
        """让服务端解析语句但不执行。

        Args:
            query: 待预演的查询计划。

        Raises:
            InvalidQueryError: 语法错误或语句结构非法。
            GraphUnavailableError: 连接失败。
        """
        ...


@runtime_checkable
class EmbeddingPort(Protocol):
    """文本向量化（BGE-M3）。"""

    @property
    def dimension(self) -> int:
        """返回向量维度。

        Returns:
            稠密向量维度，当前为 1024。
        """
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文档文本。

        Args:
            texts: 待编码文本序列，允许为空。

        Returns:
            与输入顺序一致的向量列表；输入为空时返回空列表。

        Raises:
            EmbeddingUnavailableError: 模型缺失或编码失败。
        """
        ...

    def embed_query(self, text: str) -> list[float]:
        """编码一个查询文本。

        Args:
            text: 用户问题或检索 query。

        Returns:
            单条稠密向量。

        Raises:
            EmbeddingUnavailableError: 模型缺失、编码失败或结果为空。
        """
        ...


@runtime_checkable
class VectorPort(Protocol):
    """向量检索（Milvus Lite）。"""

    def search(self, vector: Sequence[float], top_k: int) -> list[DocumentHit]:
        """按向量相似度召回文本块。

        Args:
            vector: 查询向量。
            top_k: 召回条数上限。

        Returns:
            按相似度降序排列的命中列表（retriever 标记为 dense）。

        Raises:
            VectorUnavailableError: 集合不可用或检索失败。
        """
        ...

    def upsert(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> int:
        """批量写入或覆盖文本块及其向量。

        Args:
            chunks: 文本块序列。
            vectors: 与 chunks 一一对应的向量序列。

        Returns:
            实际写入条数。

        Raises:
            VectorUnavailableError: 写入失败。
            ValueError: chunks 与 vectors 长度不一致。
        """
        ...

    def count(self) -> int:
        """返回集合内向量条数。

        Returns:
            当前集合行数。

        Raises:
            VectorUnavailableError: 集合不可用。
        """
        ...

    def reset(self) -> None:
        """清空并重建集合（摄入脚本与重建接口使用）。

        Raises:
            VectorUnavailableError: 重建失败。
        """
        ...


@runtime_checkable
class LexicalPort(Protocol):
    """稀疏检索（BM25）。"""

    def search(self, query: str, top_k: int) -> list[DocumentHit]:
        """按关键词相关性召回文本块。

        Args:
            query: 查询文本。
            top_k: 召回条数上限。

        Returns:
            按 BM25 分数降序排列的命中列表（retriever 标记为 bm25）。

        Raises:
            VectorUnavailableError: 索引文件缺失或损坏。
        """
        ...

    def build(self, chunks: Sequence[DocumentChunk]) -> int:
        """用给定文本块重建索引并持久化。

        Args:
            chunks: 全量文本块。

        Returns:
            索引内文档数。
        """
        ...

    def count(self) -> int:
        """返回索引内文档数。

        Returns:
            文档数量；索引不可读时返回 0（实现方自行吞异常）。
        """
        ...


@runtime_checkable
class LLMPort(Protocol):
    """大模型文本生成。失败必须抛 LLMUnavailable 而不是返回空串。"""

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> str:
        """执行一次单轮补全。

        Args:
            system: 系统提示词。
            user: 用户提示词。
            temperature: 可选采样温度，None 表示使用客户端默认值。
            timeout_s: 本次调用的超时秒数，None 表示使用客户端默认超时。

        Returns:
            非空的模型输出文本（已去除首尾空白）。

        Raises:
            LLMUnavailableError: 未配置密钥、调用失败或返回空内容。
        """
        ...

    @property
    def available(self) -> bool:
        """判断模型是否已配置可用。

        Returns:
            True 表示具备调用条件（不代表网络一定连通）。
        """
        ...


@runtime_checkable
class ToolCallingPort(Protocol):
    """支持工具调用（function calling）的大模型端口。

    消息采用 OpenAI 兼容的 chat 格式（`role` / `content` / `tool_calls` / `tool_call_id`），
    这是唯一允许的"协议形状"泄漏：模型生态事实上的标准，换成自定义结构只会更糟。
    """

    def complete_with_tools(
        self,
        system: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
        *,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> ToolTurn:
        """执行一轮带工具定义的补全。

        Args:
            system: 系统提示词。
            messages: 对话历史（OpenAI 兼容格式）。
            tools: 工具定义列表（JSON Schema）。
            temperature: 可选采样温度。
            timeout_s: 本次调用的超时秒数；None 表示使用客户端默认值。
                调用方用它把剩余预算传下来，避免单次调用突破总时限。

        Returns:
            `ToolTurn`：要么带工具调用请求，要么带最终正文。

        Raises:
            LLMUnavailableError: 未配置、调用失败、超时或模型不支持工具调用。
        """
        ...

    @property
    def available(self) -> bool:
        """判断模型是否已配置可用。

        Returns:
            True 表示具备调用条件。
        """
        ...


@runtime_checkable
class CachePort(Protocol):
    """回答缓存。故障不得影响主流程。"""

    def get(self, key: str) -> Answer | None:
        """读取缓存回答。

        Args:
            key: 归一化问题文本。

        Returns:
            命中的 Answer；未命中或已过期返回 None。
        """
        ...

    def set(self, key: str, value: Answer, ttl_s: int | None = None) -> None:
        """写入缓存回答。

        Args:
            key: 归一化问题文本。
            value: 待缓存回答。
            ttl_s: 自定义过期秒数；None 表示使用实现默认值。
        """
        ...

    def clear(self) -> None:
        """清空全部缓存。"""
        ...
