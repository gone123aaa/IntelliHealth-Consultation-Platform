"""懒加载实体链接器：Neo4j 未就绪时不阻断服务启动（NFR-AVA-01）。

职责：
- 首次调用时才从图谱拉取全量实体名并构建链接器，避免启动强依赖 Neo4j。
- 构建过程加锁，保证并发首问只构建一次。

主要定义：
- 类：LazyEntityLinker。
"""

from __future__ import annotations

import threading
from typing import Mapping, Sequence

from contexts.medical_qa.domain.intent.entity_linker import EntityLinker
from contexts.medical_qa.domain.model import Entity
from contexts.medical_qa.domain.ports import EntityCatalogPort


class LazyEntityLinker:
    """延迟构建的实体链接器包装。

    Attributes:
        _catalog: 实体名称目录端口。
        _aliases: 别名词典。
        _linker: 实际链接器，构建前为 None。
        _lock: 构建锁。
    """

    def __init__(self, catalog: EntityCatalogPort, aliases: Mapping[str, str] | None = None) -> None:
        """保存依赖，不立即构建。

        Args:
            catalog: 实体名称目录端口。
            aliases: 别名 → 标准名映射。
        """
        self._catalog = catalog
        self._aliases = dict(aliases or {})
        self._linker: EntityLinker | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        """判断链接器是否已构建。

        Returns:
            True 表示已完成首次构建。
        """
        return self._linker is not None

    def _get(self) -> EntityLinker:
        """获取链接器，必要时构建（双重检查加锁）。

        Returns:
            已构建的 EntityLinker。

        Raises:
            GraphUnavailableError: 拉取实体名称失败（由 catalog 抛出）。
        """
        if self._linker is not None:
            return self._linker
        with self._lock:
            if self._linker is None:
                self._linker = EntityLinker(self._catalog.names(), aliases=self._aliases)
        return self._linker

    def link(self, text: str) -> list[Entity]:
        """识别文本中的实体。

        Args:
            text: 用户问句。

        Returns:
            实体列表；无命中时返回空列表。
        """
        return self._get().link(text)

    def suggest(self, terms: Sequence[str]) -> list[tuple[str, str]]:
        """给出「图里是不是叫别的名字」的建议（转发给实际链接器）。

        Args:
            terms: 问句里出现的实体名。

        Returns:
            [(用户说的词, 图谱里的标准名)]。
        """
        return self._get().suggest(terms)

    def warmup(self) -> None:
        """预热：提前构建链接器，避免首问延迟尖峰。"""
        self._get()
