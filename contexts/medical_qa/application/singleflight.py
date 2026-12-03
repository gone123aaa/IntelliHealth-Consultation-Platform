"""并发单飞：相同问题同时到达时只计算一次（FR-029）。

职责：
- 同一 key 的并发调用只由第一个调用者执行，其余等待并复用结果。
- 执行异常会广播给所有等待者；失败后允许重试。

主要定义：
- 类：SingleFlight。
"""

from __future__ import annotations

import threading
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class SingleFlight:
    """按 key 合并并发调用的去重器。

    Attributes:
        _lock: 保护 _inflight 的锁。
        _inflight: key → (完成事件, 结果槽)。
    """

    def __init__(self) -> None:
        """初始化空的进行中表。"""
        self._lock = threading.Lock()
        self._inflight: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

    def do(self, key: str, fn: Callable[[], T]) -> T:
        """执行或复用同 key 的计算。

        Args:
            key: 去重键（通常是归一化问题）。
            fn: 实际计算函数，无参数。

        Returns:
            计算结果。

        Raises:
            BaseException: 原样抛出首个调用者遇到的异常。
        """
        with self._lock:
            existing = self._inflight.get(key)
            if existing is None:
                event = threading.Event()
                slot: dict[str, Any] = {}
                self._inflight[key] = (event, slot)
                leader = True
            else:
                event, slot = existing
                leader = False

        # 非首个调用者：等待结果；超时后自行计算兜底
        if not leader:
            event.wait(timeout=60)
            if "value" in slot:
                return slot["value"]
            if "error" in slot:
                raise slot["error"]
            return fn()

        try:
            value = fn()
        except BaseException as exc:
            # 异常也要唤醒等待者，否则它们会一直阻塞
            slot["error"] = exc
            event.set()
            with self._lock:
                self._inflight.pop(key, None)
            raise
        slot["value"] = value
        event.set()
        with self._lock:
            self._inflight.pop(key, None)
        return value
