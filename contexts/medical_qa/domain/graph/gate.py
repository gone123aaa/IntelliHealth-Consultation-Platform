"""NL2Cypher 的资格判定与锚定校验。

职责：
- 判断一个问题是否「够资格」交给模型生成 Cypher（R1）。
- 为锚定校验构造一条只读查询（R3）：结果必须挂在锚点上。

主要定义：
- 数据类：GateDecision。
- 函数：decide（资格判定）、build_anchor_probe（锚定校验查询）。

设计取舍（docs/08 §5.3）：
- 只有一个锚点、且意图是开放问题时一律不生成。这类问题问的是图谱里没有的关系
  （咖啡、遗传、熬夜），模型仍会生成一条能查出东西的查询——实测 8 道开放题里
  7 道答非所问，全部出自这一格。
- 两个及以上锚点放行：复合问法（「高血压合并糖尿病怎么吃」）是模板表达不了的
  结构，但结果可以逐个锚点校验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import Entity, GraphQuery

# 判定原因：写入 meta.gate，便于统计「哪些问题被拦」「为什么被拦」
REASON_INTENT_ANCHOR = "intent_anchor"
REASON_MULTI_ANCHOR = "multi_anchor"
REASON_SINGLE_ANCHOR_OPEN = "single_anchor_open"
REASON_NO_ANCHOR = "no_anchor"
REASON_RESULT_NOT_ANCHORED = "result_not_anchored"


@dataclass(frozen=True, slots=True)
class GateDecision:
    """一次资格判定的结果。

    Attributes:
        allowed: 是否允许生成 Cypher。
        reason: 判定原因（见 REASON_* 常量）。
        anchors: 用于锚定校验的实体；被拦时保留已有锚点供统计。
    """

    allowed: bool
    reason: str
    anchors: tuple[Entity, ...] = ()


def decide(intent: Intent, entities: Sequence[Entity]) -> GateDecision:
    """判断是否允许为该问题生成 Cypher。

    规则（按顺序）：
    1. 图谱意图 + 该意图的主体实体 → 放行（模板已在同一关系族里查空）。
    2. 至少两个不同实体 → 放行（复合问法）。
    3. 只有一个实体 → 拦下（单锚点开放问法）。
    4. 没有实体 → 拦下（没有校验基准）。

    Args:
        intent: 分类器给出的主意图。
        entities: 已链接的实体，顺序即出现顺序。

    Returns:
        判定结果。
    """
    spec = SPECS.get(intent)
    if spec is not None and spec.kind in ("relation", "property") and spec.subject is not None:
        anchors = tuple(entity for entity in entities if entity.label is spec.subject)
        if anchors:
            return GateDecision(True, REASON_INTENT_ANCHOR, anchors)

    if len({entity.name for entity in entities}) >= 2:
        return GateDecision(True, REASON_MULTI_ANCHOR, tuple(entities))
    if entities:
        return GateDecision(False, REASON_SINGLE_ANCHOR_OPEN, tuple(entities))
    return GateDecision(False, REASON_NO_ANCHOR, ())


def build_anchor_probe(anchor: Entity, names: Sequence[str]) -> GraphQuery:
    """构造锚定校验查询：结果里是否有节点沿一跳连回锚点。

    用 `count(DISTINCT x.name)` 而不是 `EXISTS`：返回值可以直接进日志与统计，
    实测 20 行结果集上 8–30 ms（首次含计划编译约 35 ms）。

    Args:
        anchor: 锚点实体（带标签，用于缩小扫描范围）。
        names: 待校验的结果名称，最多取前 20 个。

    Returns:
        只读查询计划；`hit` 为命中的不同名称数。
    """
    label = anchor.label.value
    rows = [name for name in names if name][:20]
    cypher = (
        f"MATCH (a:{label} {{name: $name}})-[]-(x)\n"
        "WHERE x.name IN $rows\n"
        "RETURN count(DISTINCT x.name) AS hit"
    )
    return GraphQuery(
        cypher=prepare(cypher, limit=1),
        params={"name": anchor.name, "rows": rows},
        intent="ANCHOR_PROBE",
    )
