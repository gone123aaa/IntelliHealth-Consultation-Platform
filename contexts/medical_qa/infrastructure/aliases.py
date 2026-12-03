"""实体别名词典加载。

职责：
- 从 JSON 文件读取「别名 → 标准名」映射，供实体链接使用。
- 文件缺失或格式损坏时返回空表，不影响服务启动。

主要定义：
- 函数：load_aliases。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_aliases(path: Path) -> dict[str, str]:
    """读取实体别名词典：{"aliases": {"血压高": "高血压"}}。

    Args:
        path: 别名词典 JSON 路径。

    Returns:
        别名 → 标准名的映射；文件缺失、损坏或结构非法时返回空字典。
    """
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("alias file unreadable: %s", exc)
        return {}
    # 兼容两种写法：{"aliases": {...}} 或直接 {...}
    if isinstance(data, dict) and isinstance(data.get("aliases"), dict):
        data = data["aliases"]
    if not isinstance(data, dict):
        return {}
    result: dict[str, str] = {}
    for alias, canonical in data.items():
        if isinstance(alias, str) and isinstance(canonical, str) and alias.strip() and canonical.strip():
            result[alias.strip()] = canonical.strip()
    return result
