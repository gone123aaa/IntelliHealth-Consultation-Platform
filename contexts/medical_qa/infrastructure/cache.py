"""进程内回答缓存：TTL + LRU，线程安全；任何异常都不影响主流程。

职责：
- 实现 CachePort：按归一化问题缓存 Answer，支持过期与容量淘汰。
- 读写异常全部吞掉，缓存故障不得导致问答失败。

主要定义：
- 类：TtlCache。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

from contexts.medical_qa.domain.model import Answer
from contexts.medical_qa.domain.ports import CachePort


class TtlCache(CachePort):
    """TTL + LRU 的内存缓存。

    Attributes:
        _ttl: 默认过期秒数。
        _maxsize: 最大条目数。
        _data: 有序字典，值为 (过期时间, Answer)。
        _lock: 互斥锁。
        hits: 命中次数（监控用）。
        misses: 未命中次数（监控用）。
    """

    def __init__(self, ttl_s: int = 600, maxsize: int = 512) -> None:
        """初始化缓存。

        Args:
            ttl_s: 默认过期秒数，最小 1。
            maxsize: 最大条目数，最小 1。
        """
        self._ttl = max(1, ttl_s)
        self._maxsize = max(1, maxsize)
        self._data: "OrderedDict[str, tuple[float, Answer]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Answer | None:
        """读取缓存。

        Args:
            key: 缓存键。

        Returns:
            命中的 Answer；未命中、已过期或读取出错返回 None。
        """
        try:
            now = time.monotonic()
            with self._lock:
                item = self._data.get(key)
                if item is None:
                    self.misses += 1
                    return None
                expires_at, value = item
                if expires_at < now:
                    # 惰性删除过期项
                    self._data.pop(key, None)
                    self.misses += 1
                    return None
                self._data.move_to_end(key)
                self.hits += 1
                return value
        except Exception:
            return None

    def set(self, key: str, value: Answer, ttl_s: int | None = None) -> None:
        """写入缓存并做容量淘汰。

        Args:
            key: 缓存键。
            value: 待缓存回答。
            ttl_s: 自定义过期秒数；None 使用默认值。
        """
        try:
            ttl = self._ttl if ttl_s is None else max(1, ttl_s)
            with self._lock:
                self._data[key] = (time.monotonic() + ttl, value)
                self._data.move_to_end(key)
                while len(self._data) > self._maxsize:
                    self._data.popitem(last=False)
        except Exception:
            return

    def clear(self) -> None:
        """清空全部缓存。"""
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        """返回当前缓存条目数。

        Returns:
            未过期的条目数（过期项在读取时才清理）。
        """
        with self._lock:
            return len(self._data)
