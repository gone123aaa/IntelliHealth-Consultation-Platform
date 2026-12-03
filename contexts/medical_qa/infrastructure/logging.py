"""统一日志配置。

职责：
- 设置根日志格式与级别，并降低第三方库噪音。

主要定义：
- 常量：_FORMAT。
- 函数：configure_logging。
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """配置根日志器与第三方库级别。

    Args:
        level: 日志级别名称，如 INFO / DEBUG。
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # 第三方库默认较吵，统一压到 WARNING
    for noisy in ("neo4j", "httpx", "httpcore", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
