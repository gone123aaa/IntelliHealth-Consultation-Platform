"""领域异常。

职责：
- 统一定义问答链路的可预期错误，区分「对外文案」与「内部排查信息」。

主要定义：
- DomainError：基类，携带 code / user_message / detail / cause。
- ConfigurationError、GraphUnavailableError、VectorUnavailableError、
  EmbeddingUnavailableError、LLMUnavailableError、InvalidQueryError、
  UnsafeQueryError、UnsupportedQuestionError、EmptyResultError。

约定：`user_message` 是可直接展示给用户的文案，不含任何内部细节；
`str(exc)` 保留排查信息，仅进日志。
"""

from __future__ import annotations


class DomainError(Exception):
    """领域异常基类：对外安全文案 + 对内排查详情分离。

    Attributes:
        code: 机器可读错误码，服务内部与日志使用。
        user_message: 可直接返回给用户的中文提示。
        detail: 内部排查信息，禁止直接返回给用户。
    """

    code: str = "domain_error"
    user_message: str = "服务暂时无法处理该请求，请稍后再试。"

    def __init__(self, detail: str = "", *, cause: BaseException | None = None) -> None:
        """构造领域异常。

        Args:
            detail: 内部排查信息，例如底层 SDK 报错摘要。
            cause: 原始异常，写入 __cause__ 便于日志追溯。
        """
        super().__init__(detail)
        self.detail = detail
        self.__cause__ = cause


class ConfigurationError(DomainError):
    """配置缺失或非法（如必填密钥为空）。"""

    code = "configuration_error"
    user_message = "服务配置不完整，暂时无法提供问答。"


class GraphUnavailableError(DomainError):
    """Neo4j 连接失败、查询超时或服务端报错。"""

    code = "graph_unavailable"
    user_message = "知识库暂时不可用，正在尝试其他方式为您查找。"


class VectorUnavailableError(DomainError):
    """Milvus 或 BM25 索引不可用。"""

    code = "vector_unavailable"
    user_message = "资料检索暂时不可用，正在尝试其他方式为您查找。"


class EmbeddingUnavailableError(DomainError):
    """向量模型缺失或编码失败。"""

    code = "embedding_unavailable"
    user_message = "文本处理组件暂时不可用，请稍后再试。"


class LLMUnavailableError(DomainError):
    """大模型未配置、调用失败或返回空内容。"""

    code = "llm_unavailable"
    user_message = "回答生成组件暂时不可用，已为您切换到基础回答方式。"


class InvalidQueryError(DomainError):
    """查询语法或结构非法（非安全类）。"""

    code = "invalid_query"
    user_message = "该问题无法执行，请换一种问法。"


class ShapeRejectedError(InvalidQueryError):
    """生成的查询形状不对：多实体没有连到同一个变量。

    与普通 `InvalidQueryError` 分开，是为了让调用方在重试仍失败时给出
    「这类比较题图谱答不了」的专门文案，而不是笼统的「未能构造查询」。
    """

    code = "shape_rejected"
    user_message = "图谱里无法把多个实体放在一起比较，建议分别提问。"


class UnsafeQueryError(DomainError):
    """查询包含写操作、多语句、注释等被禁止的内容。"""

    code = "unsafe_query"
    user_message = "该请求包含不被允许的查询操作，已拒绝执行。"


class UnsupportedQuestionError(DomainError):
    """问题超出当前系统可理解范围。"""

    code = "unsupported_question"
    user_message = "暂时无法理解该问题，请补充疾病、症状或健康相关信息。"


class EmptyResultError(DomainError):
    """查询成功但没有数据；调用方通常转为“依据不足”而非报错。"""

    code = "empty_result"
    user_message = "当前没有找到与该问题直接相关的信息。"
