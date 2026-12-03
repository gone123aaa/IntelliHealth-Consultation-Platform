"""规则多跳计划：由意图与实体推导确定的查询序列。

职责：
- 把「主意图 + 并列意图 + 已识别实体」翻译成有序的查询计划（`HopSpec`）。
- 提供「药品 → 厂商」这一跳的构造，供 graph 模式与 agent 的确定性路径共用。

主要定义：
- 数据类：HopSpec。
- 函数：plan_hops、producer_hops。

设计意图：`graph` 与 `agent` 的数据源相同，唯一差别是**谁决定调用顺序**——
这里决定用规则，agent 决定用模型。把规则收敛到本模块，两边才能共用同一套计划。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import Entity, EntityLabel

MAX_HOPS = 4


@dataclass(frozen=True, slots=True)
class HopSpec:
    """一跳查询：用哪个意图、查哪个实体。

    Attributes:
        intent: 本跳意图。
        entity: 本跳主体实体。
    """

    intent: Intent
    entity: Entity

    @property
    def key(self) -> tuple[str, str]:
        """去重键：意图 + 实体名。

        Returns:
            (意图枚举值, 实体名)。
        """
        return (self.intent.value, self.entity.name)


def plan_hops(
    primary: Intent,
    alternates: Sequence[Intent] = (),
    entities: Sequence[Entity] = (),
    *,
    max_hops: int = MAX_HOPS,
) -> tuple[HopSpec, ...]:
    """按意图优先级推导查询序列。

    规则：
    - 主意图在前，并列意图按分类器给出的顺序跟进，重复意图只保留一次。
    - 每个意图取第一个标签匹配的实体；找不到实体就跳过该跳。
    - 非图谱意图（`kind == "none"`）与无主体意图一律跳过。
    - 总跳数不超过 `max_hops`。

    Args:
        primary: 主意图。
        alternates: 并列候选意图。
        entities: 已识别的实体（顺序即链接器的匹配顺序）。
        max_hops: 跳数上限。

    Returns:
        去重后的查询计划，可能为空（例如开放式问题）。
    """
    ordered: list[Intent] = []
    for intent in (primary, *alternates):
        if intent not in ordered:
            ordered.append(intent)

    hops: list[HopSpec] = []
    seen: set[tuple[str, str]] = set()
    labels: dict[str, EntityLabel] = {}
    for intent in ordered:
        if len(hops) >= max(1, max_hops):
            break
        spec = SPECS.get(intent)
        if spec is None or spec.kind == "none" or spec.subject is None:
            continue
        entity = next((item for item in entities if item.label == spec.subject), None)
        if entity is None:
            continue
        hop = HopSpec(intent=intent, entity=entity)
        if hop.key in seen:
            continue
        # 同名不同标签只保留先到的那一跳：`腹痛` 既是症状又是病名，
        # 否则回答里会先列「腹痛关联的病」再接一段「腹痛的症状」
        previous = labels.get(entity.name)
        if previous is not None and previous is not entity.label:
            continue
        labels.setdefault(entity.name, entity.label)
        seen.add(hop.key)
        hops.append(hop)
    return tuple(hops)


def producer_hops(drug_names: Sequence[str], *, max_drugs: int = 2) -> tuple[HopSpec, ...]:
    """构造「药品 → 厂商」跳，最多取前几个药。

    Args:
        drug_names: 药名序列，允许重复。
        max_drugs: 最多展开几个药。

    Returns:
        厂商查询计划；没有药名时为空元组。
    """
    unique = list(dict.fromkeys(name for name in drug_names if name))
    return tuple(
        HopSpec(intent=Intent.DRUG_PRODUCER, entity=Entity(name=name, label=EntityLabel.DRUG))
        for name in unique[: max(1, max_drugs)]
    )
