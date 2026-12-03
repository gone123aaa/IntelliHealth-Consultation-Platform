"""DeepSeek（OpenAI 兼容）LLM 适配器。

职责：
- 实现 LLMPort：单轮补全，异常统一转换为 LLMUnavailableError。
- 只在基础设施层出现 LangChain/OpenAI SDK，领域层只看到端口。

主要定义：
- 类：DeepSeekLLM。

约束：任何失败都转成 LLMUnavailableError，禁止向上抛 SDK 异常或返回空串。
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from contexts.medical_qa.domain.errors import LLMUnavailableError
from contexts.medical_qa.domain.model import ToolRequest, ToolTurn
from contexts.medical_qa.domain.ports import LLMPort, ToolCallingPort
from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)


class DeepSeekLLM(LLMPort, ToolCallingPort):
    """基于 LangChain ChatOpenAI 的大模型适配器。

    Attributes:
        _settings: 运行配置。
        _client: 懒创建的 ChatOpenAI 客户端。
        _lock: 客户端创建锁。
    """

    def __init__(self, settings: Settings) -> None:
        """保存配置，不立即创建客户端。

        Args:
            settings: 运行配置。
        """
        self._settings = settings
        self._client = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """判断是否配置了 API Key。

        Returns:
            True 表示具备调用条件（不保证网络可用）。
        """
        return self._settings.llm_configured

    def _get_client(self):
        """获取或创建 ChatOpenAI 客户端（双重检查加锁）。

        Returns:
            ChatOpenAI 实例。
        """
        if self._client is None:
            with self._lock:
                if self._client is None:
                    from langchain_openai import ChatOpenAI

                    self._client = ChatOpenAI(
                        model=self._settings.llm_model,
                        api_key=self._settings.deepseek_api_key.get_secret_value(),
                        base_url=self._settings.deepseek_api_base,
                        temperature=self._settings.llm_temperature,
                        timeout=self._settings.llm_timeout_s,
                        max_retries=self._settings.llm_max_retries,
                        max_tokens=self._settings.llm_max_tokens,
                    )
        return self._client

    def ping(self, *, timeout_s: float = 8.0) -> str:
        """用最小代价真实调用一次模型，验证密钥、网络与模型可用。

        只要求 1 个 token，供管理端深检使用；不写入任何业务状态。

        Args:
            timeout_s: 本次调用超时（秒）。

        Returns:
            当前使用的模型名。

        Raises:
            LLMUnavailableError: 未配置密钥、调用失败或返回空内容。
        """
        if not self.available:
            raise LLMUnavailableError("deepseek api key is not configured")
        try:
            from langchain_core.messages import HumanMessage

            bound = self._get_client().bind(max_tokens=1)
            try:
                result = bound.invoke([HumanMessage(content="ping")], timeout=timeout_s)
            except TypeError:
                # 个别 LangChain 版本不接受 invoke 级 timeout，退回客户端默认超时
                result = bound.invoke([HumanMessage(content="ping")])
            text = (result.content or "").strip()
        except Exception as exc:
            logger.warning("llm ping failed: %s", type(exc).__name__)
            raise LLMUnavailableError("deepseek ping failed", cause=exc) from exc
        if not text:
            raise LLMUnavailableError("deepseek ping returned empty content")
        return self._settings.llm_model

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
        if not self.available:
            raise LLMUnavailableError("deepseek api key is not configured")
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            client = self._get_client()
            messages = [SystemMessage(content=system), HumanMessage(content=user)]
            # 需要覆盖温度时通过 bind 生成一次性配置，不影响共享客户端
            if temperature is not None:
                client = client.bind(temperature=temperature)
            result = self._invoke(client, messages, timeout_s)
            text = (result.content or "").strip()
        except Exception as exc:
            logger.warning("llm call failed: %s", type(exc).__name__)
            raise LLMUnavailableError("deepseek call failed", cause=exc) from exc
        if not text:
            raise LLMUnavailableError("deepseek returned empty content")
        return text

    @staticmethod
    def _invoke(client: Any, messages: list[Any], timeout_s: float | None) -> Any:
        """按需带上单次调用超时。

        Args:
            client: 已绑定参数的 LangChain 可调用对象。
            messages: 待发送的消息列表。
            timeout_s: 超时秒数；None 表示用客户端默认值。

        Returns:
            模型返回的消息对象。
        """
        if timeout_s is None:
            return client.invoke(messages)
        try:
            return client.invoke(messages, timeout=timeout_s)
        except TypeError:
            # 个别 LangChain 版本不接受 invoke 级 timeout，退回客户端默认超时
            return client.invoke(messages)

    def complete_with_tools(
        self,
        system: str,
        messages,
        tools,
        *,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> ToolTurn:
        """执行一轮带工具定义的补全。

        Args:
            system: 系统提示词。
            messages: OpenAI 兼容的对话历史。
            tools: 工具定义（JSON Schema）。
            temperature: 可选采样温度。
            timeout_s: 本次调用超时；用于把剩余预算传给底层 HTTP 客户端。

        Returns:
            `ToolTurn`：工具调用请求或最终正文。

        Raises:
            LLMUnavailableError: 未配置密钥、模型不支持工具调用、超时或调用失败。
        """
        if not self.available:
            raise LLMUnavailableError("deepseek api key is not configured")
        try:
            from langchain_core.messages import SystemMessage

            client = self._get_client()
            bound = client.bind_tools(list(tools))
            if temperature is not None:
                bound = bound.bind(temperature=temperature)
            payload = [SystemMessage(content=system)] + [_to_lc_message(item) for item in messages]
            # 剩余预算透传给底层客户端；LangChain 对不认识的 kwargs 会拒绝，故做一次降级
            if timeout_s is not None and timeout_s > 0:
                try:
                    result = bound.invoke(payload, timeout=timeout_s)
                except TypeError:
                    result = bound.invoke(payload)
            else:
                result = bound.invoke(payload)
            raw_calls = getattr(result, "tool_calls", None) or []
            calls = tuple(
                ToolRequest(
                    name=str(call.get("name") or ""),
                    args=dict(call.get("args") or {}),
                    call_id=call.get("id"),
                )
                for call in raw_calls
                if call.get("name")
            )
            content = (result.content or "").strip()
        except LLMUnavailableError:
            raise
        except Exception as exc:
            logger.warning("llm tool call failed: %s", type(exc).__name__)
            raise LLMUnavailableError("deepseek tool call failed", cause=exc) from exc
        if not content and not calls:
            raise LLMUnavailableError("deepseek returned neither content nor tool calls")
        return ToolTurn(content=content, calls=calls)


def _to_lc_message(message):
    """把 OpenAI 兼容的消息字典转换为 LangChain 消息对象。

    Args:
        message: 含 role 的字典。

    Returns:
        SystemMessage / HumanMessage / AIMessage / ToolMessage。
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    role = str(message.get("role") or "user")
    content = message.get("content") or ""
    if role == "system":
        return SystemMessage(content=content)
    if role == "assistant":
        return AIMessage(content=content, tool_calls=_to_lc_tool_calls(message.get("tool_calls")))
    if role == "tool":
        return ToolMessage(
            content=content,
            tool_call_id=str(message.get("tool_call_id") or ""),
        )
    return HumanMessage(content=content)


def _to_lc_tool_calls(raw) -> list[dict]:
    """把 OpenAI 形状的 tool_calls 归一为 LangChain 期望的形状。

    OpenAI：`{"id", "type", "function": {"name", "arguments": "<json 字符串>"}}`
    LangChain：`{"name", "args": {...}, "id"}`

    Args:
        raw: 原始 tool_calls 列表，可能是 None。

    Returns:
        LangChain 形状的调用列表。
    """
    calls: list[dict] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = function.get("name") or item.get("name")
        if not name:
            continue
        args = function.get("arguments", item.get("args"))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        calls.append(
            {
                "name": str(name),
                "args": args if isinstance(args, dict) else {},
                "id": item.get("id") or item.get("call_id"),
            }
        )
    return calls
