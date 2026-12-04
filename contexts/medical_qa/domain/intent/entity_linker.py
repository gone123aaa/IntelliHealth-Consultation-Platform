"""实体链接：把自然语言问题里的词映射到图谱实体名。

职责：
- 用图谱全量名称构建内存词典，在归一化问句上做「最长匹配优先、互不重叠」的滑动扫描。
- 支持别名词典与药品剂型去尾（用户说「阿莫西林」也能命中「阿莫西林胶囊」）。

主要定义：
- 常量：DEFAULT_MIN_LEN / _DOSAGE_SUFFIXES / _ALIAS_PREFERENCE
- 函数：_strip_dosage / _pick_alias_target / group_catalog
- 类：EntityLinker（链接器）

策略说明：
- 图谱写的是原名（含空格/全角符号），匹配用归一化 key，回填时仍用原名，保证 Cypher 参数命中。
- 别名词典（dict/entity_aliases.json）优先于原名。
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from contexts.medical_qa.domain.model import Entity, EntityLabel, normalize_text

DEFAULT_MIN_LEN = 2

# 中文里把两个实体连起来的连接词；拆分只在这些位置尝试
_CONNECTIVES = ("和", "与", "及", "、")

# 用户常省略剂型直接说药品名（“阿莫西林”），从目录里的“阿莫西林胶囊”反推。
_DOSAGE_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "缓释胶囊",
            "缓释片",
            "控释片",
            "肠溶胶囊",
            "肠溶片",
            "分散片",
            "咀嚼片",
            "泡腾片",
            "口腔崩解片",
            "阴道泡腾片",
            "软胶囊",
            "滴丸",
            "含片",
            "胶囊",
            "颗粒",
            "颗粒剂",
            "口服液",
            "口服溶液",
            "注射液",
            "粉针剂",
            "喷雾剂",
            "鼻喷雾剂",
            "气雾剂",
            "粉雾剂",
            "吸入剂",
            "糖浆",
            "混悬液",
            "干混悬剂",
            "乳膏",
            "软膏",
            "贴剂",
            "栓剂",
            "滴眼液",
            "眼药水",
            "滴耳液",
            "滴剂",
            "含漱液",
            "合剂",
            "溶液",
            "凝胶",
            "洗剂",
            "搽剂",
            "膜剂",
            "煎膏剂",
            "酒剂",
            "茶剂",
            "胶浆",
            "乳剂",
            "涂剂",
            "片",
            "丸",
            "散",
            "膏",
            "酊",
            "露",
            "水",
        },
        key=len,
        reverse=True,
    )
)

# 别名落到同名多标签实体时，优先按“症状 → 疾病 → …”解释。
_ALIAS_PREFERENCE: tuple[EntityLabel, ...] = (
    EntityLabel.SYMPTOM,
    EntityLabel.DISEASE,
    EntityLabel.DRUG,
    EntityLabel.FOOD,
    EntityLabel.CHECK,
    EntityLabel.DEPARTMENT,
    EntityLabel.PRODUCER,
)


def _strip_dosage(key: str) -> str:
    """去掉药品名末尾的剂型后缀，得到可能被用户省略的「主名」。

    Args:
        key: 归一化后的药品名称（如「阿莫西林胶囊」）。

    Returns:
        去掉剂型后的主名（如「阿莫西林」）；没有可剥离后缀时原样返回。
    """
    for suffix in _DOSAGE_SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)]
    return key


def _pick_alias_target(
    targets: list[tuple[EntityLabel, str]],
) -> tuple[EntityLabel, str]:
    """从同名多标签实体中挑一个确定性代表。

    Args:
        targets: 候选 (标签, 名称) 列表，至少一个元素。

    Returns:
        按 _ALIAS_PREFERENCE 排名、再按名称排序后的第一个候选。
    """
    rank = {label: index for index, label in enumerate(_ALIAS_PREFERENCE)}
    return min(targets, key=lambda item: (rank.get(item[0], len(rank)), item[1]))


class EntityLinker:
    """基于最长匹配的中文实体链接器。

    Attributes:
        _min_len: 参与匹配的最短名称长度。
        _lookup: 归一化名称 → [(标签, 原名)]。
        _stems: 去掉剂型后的药品主名 → [(标签, 原名)]。
        _aliases: 别名 key → (标签, 原名)。
        _max_len: 词表中最长 key 的长度，用于限定扫描窗口。
    """

    def __init__(
        self,
        catalog: Mapping[EntityLabel, Sequence[str]],
        aliases: Mapping[str, str] | None = None,
        min_len: int = DEFAULT_MIN_LEN,
    ) -> None:
        """构建内存词典。

        Args:
            catalog: {实体标签: 名称序列}，通常来自 Neo4j 全量名称。
            aliases: 别名 → 标准名映射，目标名必须存在于 catalog。
            min_len: 最短匹配长度，默认 2，避免单字误命中。
        """
        self._min_len = min_len
        self._lookup: dict[str, list[tuple[EntityLabel, str]]] = {}
        self._stems: dict[str, list[tuple[EntityLabel, str]]] = {}
        self._max_len = 0

        for label, names in catalog.items():
            for name in names:
                key = normalize_text(name)
                if len(key) < min_len:
                    continue
                self._lookup.setdefault(key, [])
                entry = (EntityLabel(label), name)
                if entry not in self._lookup[key]:
                    self._lookup[key].append(entry)
                # 仅药品需要额外建立“去剂型主名”索引
                if EntityLabel(label) is EntityLabel.DRUG:
                    stem = _strip_dosage(key)
                    if len(stem) >= min_len and stem != key:
                        bucket = self._stems.setdefault(stem, [])
                        if entry not in bucket:
                            bucket.append(entry)

        self._aliases: dict[str, tuple[EntityLabel, str]] = {}
        for alias, canonical in (aliases or {}).items():
            alias_key = normalize_text(alias)
            canonical_key = normalize_text(canonical)
            if len(alias_key) < min_len:
                continue
            targets = self._lookup.get(canonical_key)
            if not targets:
                continue
            target = _pick_alias_target(targets)
            self._aliases[alias_key] = target
            bucket = self._lookup.setdefault(alias_key, [])
            if target not in bucket:
                bucket.append(target)
            self._max_len = max(self._max_len, len(alias_key))

        for key in self._lookup:
            self._max_len = max(self._max_len, len(key))

    @property
    def vocabulary_size(self) -> int:
        """返回词表 key 数量（含别名）。

        Returns:
            去重后的可匹配 key 数。
        """
        return len(self._lookup)

    def link(self, text: str) -> list[Entity]:
        """在文本中识别图谱实体。

        按窗口长度从大到小扫描，命中后占用该区间，保证「最长优先、互不重叠」；
        精确未命中时尝试药品剂型去尾，命中后标记为 contains。

        Args:
            text: 用户问句（内部会先归一化）。

        Returns:
            按出现位置排序的实体列表；无命中时返回空列表。
        """
        normalized = normalize_text(text)
        if not normalized:
            return []

        length = len(normalized)
        occupied = [False] * length
        entities: list[Entity] = []
        seen: set[tuple[str, EntityLabel]] = set()

        # 窗口从长到短，保证长名称优先；start 升序保证同一长度取最靠前
        for span in range(min(self._max_len, length), self._min_len - 1, -1):
            for start in range(0, length - span + 1):
                if occupied[start]:
                    continue
                end = start + span
                if any(occupied[start:end]):
                    continue
                key = normalized[start:end]
                targets = self._lookup.get(key)
                kind = "exact"
                if not targets:
                    stem_targets = self._stems.get(key)
                    if not stem_targets:
                        continue
                    # 只取一个确定性代表，避免一个药品简称生成多个实体
                    targets = [
                        min(
                            stem_targets,
                            key=lambda item: (len(normalize_text(item[1])), item[1]),
                        )
                    ]
                    kind = "contains"
                alias = self._aliases.get(key) if kind == "exact" else None
                for label, name in targets:
                    if (name, label) in seen:
                        continue
                    seen.add((name, label))
                    entities.append(
                        Entity(
                            name=name,
                            label=label,
                            matched_text=key,
                            match="alias" if alias else kind,
                            score=1.0 if kind == "exact" else 0.9,
                            position=start,
                        )
                    )
                # 命中后占用整个区间，避免重叠命中
                for i in range(start, end):
                    occupied[i] = True

        entities.sort(key=lambda e: (e.position, e.label.value))
        return _split_conjunctions(entities, self._lookup, self._min_len)

    def suggest(self, terms: Sequence[str]) -> list[tuple[str, str]]:
        """给出「图里是不是叫别的名字」的建议。

        只对查不到的词给建议：先看别名词典（发热 → 发烧），再看药品剂型主名。
        不做模糊匹配——「发热」和「发烧」没有任何共同子串，子串匹配对这类词无效，
        真正能连起来的只有别名词典。

        Args:
            terms: 用户问句里出现的实体名（原样，未归一化）。

        Returns:
            [(用户说的词, 图谱里的标准名)]；都能查到或都没有别名时为空。
        """
        pairs: list[tuple[str, str]] = []
        for term in terms:
            key = normalize_text(term)
            if not key:
                continue
            # 别名先判：别名 key 本身也被注册进词表，先看词表就永远走不到别名
            alias = self._aliases.get(key)
            if alias is not None:
                pairs.append((term, alias[1]))
                continue
            if key in self._lookup:
                continue
            stem = self._stems.get(_strip_dosage(key))
            if stem:
                pairs.append((term, stem[0][1]))
        return pairs

    def link_labels(self, text: str) -> set[EntityLabel]:
        """返回文本中出现的实体标签集合。

        Args:
            text: 用户问句。

        Returns:
            去重后的标签集合。
        """
        return {entity.label for entity in self.link(text)}


def _split_conjunctions(
    entities: Sequence[Entity],
    lookup: Mapping[str, Sequence[tuple[EntityLabel, str]]],
    min_len: int,
) -> list[Entity]:
    """把「A和B」这种整名命中拆成两个独立实体。

    图谱里有 `糖尿病和高血压` 这类把两个病写在一起的节点，最长匹配会忠实命中它，
    于是「糖尿病和高血压哪个更严重」只得到**一个**实体，`糖尿病`、`高血压` 再也没有
    机会被单独匹配。拆分条件很严：连接词两边各自都必须是词表里的 key，否则原样保留
    （`二尖瓣和主动脉瓣的疾患` 拆不开，因为右半不是节点）。

    Args:
        entities: 已按位置排好序的命中结果。
        lookup: 归一化名称 → [(标签, 原名)]，用于验证两半都真实存在。
        min_len: 最短匹配长度。

    Returns:
        拆分、去重后的实体列表，位置按「前半在原处、后半顺移」重算。
    """
    split: list[Entity] = []
    for entity in entities:
        halves = _conjunction_halves(entity, lookup, min_len)
        if halves is None:
            split.append(entity)
            continue
        offset = entity.position
        for half_key, target in halves:
            split.append(
                Entity(
                    name=target[1],
                    label=target[0],
                    matched_text=half_key,
                    match=entity.match,
                    score=entity.score,
                    position=offset,
                )
            )
            offset += len(half_key) + 1
    unique: list[Entity] = []
    seen: set[tuple[str, EntityLabel]] = set()
    for entity in split:
        key = (entity.name, entity.label)
        if key in seen:
            continue
        seen.add(key)
        unique.append(entity)
    return unique


def _conjunction_halves(
    entity: Entity,
    lookup: Mapping[str, Sequence[tuple[EntityLabel, str]]],
    min_len: int,
) -> tuple[tuple[str, tuple[EntityLabel, str]], ...] | None:
    """尝试把一条命中从连接词处切成两半。

    Args:
        entity: 待拆分的命中（`matched_text` 是问句里的原始片段）。
        lookup: 词表。
        min_len: 最短匹配长度。

    Returns:
        两半的 (key, 目标) 元组；拆不开时返回 None。
    """
    if entity.match == "alias":
        return None
    text = entity.matched_text
    for index, char in enumerate(text):
        if char not in _CONNECTIVES:
            continue
        left, right = text[:index], text[index + 1 :]
        if len(left) < min_len or len(right) < min_len:
            continue
        left_target = _half_target(lookup.get(left), entity.label)
        right_target = _half_target(lookup.get(right), entity.label)
        if left_target is None or right_target is None:
            continue
        if left_target[1] == entity.name or right_target[1] == entity.name:
            continue
        return ((left, left_target), (right, right_target))
    return None


def _half_target(
    targets: Sequence[tuple[EntityLabel, str]] | None,
    preferred: EntityLabel,
) -> tuple[EntityLabel, str] | None:
    """在一段文字对应的候选实体里挑一个：优先与整名同标签。

    Args:
        targets: 词表里该 key 的候选 (标签, 原名)。
        preferred: 整名命中的标签。

    Returns:
        选中的候选；该段不是词表里的名字时返回 None。
    """
    if not targets:
        return None
    for label, name in targets:
        if label is preferred:
            return (label, name)
    return min(targets, key=lambda item: (item[0].value, item[1]))


def group_catalog(
    items: Iterable[tuple[str, str]],
) -> dict[EntityLabel, list[str]]:
    """把 (label, name) 迭代整理成按标签分组的字典。

    Args:
        items: 形如 ("Disease", "高血压") 的迭代器。

    Returns:
        {实体标签: [名称, ...]}，所有标签都会出现（可能为空列表）。
    """
    grouped: dict[EntityLabel, list[str]] = {label: [] for label in EntityLabel}
    for label, name in items:
        grouped[EntityLabel(label)].append(name)
    return grouped
