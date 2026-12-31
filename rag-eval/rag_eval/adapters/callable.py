"""Python 函数适配器：`python:module:attr` 指向一个可调用对象。

被调用函数签名支持以下之一（自动识别）：
    fn(question=..., top_k=...)
    fn(query=..., top_k=...)
    fn(question, top_k)

返回值与 `base.coerce_hits` 接受的形式一致（dict 列表 / Hit 列表 / 带 hits 外壳的对象）。
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable

from rag_eval.adapters.base import AdapterError, RetrieverAdapter, coerce_hits
from rag_eval.models import GoldenItem, Hit


def _load_callable(target: str) -> Callable[..., Any]:
    if ":" not in target:
        raise AdapterError("python 适配器格式应为 python:模块路径:函数名")
    module_name, attr = target.rsplit(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise AdapterError(f"无法导入模块 {module_name}：{exc}") from exc
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise AdapterError(f"{module_name}:{attr} 不存在或不可调用")
    return fn


class CallableAdapter(RetrieverAdapter):
    """直接调用 Python 函数的适配器。"""

    name = "python"
    variants: tuple[str, ...] = ("default",)

    def __init__(self, target: str) -> None:
        self._target = target
        self._fn = _load_callable(target)
        params = inspect.signature(self._fn).parameters
        self._mode = "positional"
        if "question" in params:
            self._mode = "question"
        elif "query" in params:
            self._mode = "query"

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "default") -> list[Hit]:
        try:
            if self._mode == "question":
                payload = self._fn(question=item.question, top_k=top_k)
            elif self._mode == "query":
                payload = self._fn(query=item.question, top_k=top_k)
            else:
                payload = self._fn(item.question, top_k)
        except AdapterError:
            raise
        except Exception as exc:  # 第三方函数异常统一转成适配器错误
            raise AdapterError(f"{self._target} 调用失败：{exc}") from exc
        return coerce_hits(payload, top_k=top_k)

    def describe(self) -> dict[str, Any]:
        return {"adapter": "python", "target": self._target, "call_mode": self._mode}
