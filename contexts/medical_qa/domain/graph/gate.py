"""NL2Cypher 的资格判定与锚定校验。

职责：
- 判断一个问题是否「在图谱的能力范围内」（R1），结论写进 meta.gate，用于统计
  与兜底文案的选择——2026-12 起**不再决定要不要生成**，生成永远先跑。
- 为锚定校验构造一条只读查询（R3）：结果必须挂在锚点上。

主要定义：
- 数据类：GateDecision。
- 函数：decide（资格判定）、build_anchor_probe（带标签的锚定校验）、
  build_name_probe（只知道名字时的锚定校验，给 agent 的生成工具用）。

设计取舍（docs/08 §5.3、§13.6、§13.17）：
- 「图谱意图 + 该意图的主体实体」是最稳的一类：关系由意图确定，模型只是在同一
  关系族里换写法。
- 门禁前移到生成之前曾经让「比较题 / 无锚点题」在 26 ms 内被拦死，而那些题正是
  生成最能发挥的地方（docs/08 §13.17）。现在判定只用于解释：生成失败、模板也查空
  时，用 `allowed` 决定给「能力边界」还是「没查到」的文案。
- 资格判定（R1）只用于整题召回；agent 的工具入口不做 R1（意图与实体由模型显式
  给出），但**做锚定（R3）**：结果连不回实体就标记，不静默当成事实。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import Entity, GraphQuery

# 判定原因：写入 meta.gate，便于统计「哪些问题超出能力范围」「为什么」
REASON_INTENT_ANCHOR = "intent_anchor"
REASON_MULTI_ANCHOR = "multi_anchor"
REASON_NO_GRAPH_INTENT = "no_graph_intent"
REASON_NO_ANCHOR = "no_anchor"
REASON_UNANCHORED = "unanchored"


@dataclass(frozen=True, slots=True)
class GateDecision:
    """一次资格判定的结果。

    Attributes:
        allowed: 问题是否落在图谱的能力范围内；只用于 meta 与兜底文案，
            不决定是否生成（生成永远先跑）。
        reason: 判定原因（见 REASON_* 常量）。
        anchors: 用于锚定校验的实体；超范围时保留已有锚点供统计。
    """

    allowed: bool
    reason: str
    anchors: tuple[Entity, ...] = ()


def decide(intent: Intent, entities: Sequence[Entity]) -> GateDecision:
    """判断问题是否落在图谱的能力范围内。

    规则（按顺序）：
    1. 图谱意图 + 该意图的主体实体 → `intent_anchor`。
    2. 两个及以上实体 → `multi_anchor`（交集题、比较题都落在这里）。
    3. 没有可映射到图谱关系的意图（单实体开放问法）→ `no_graph_intent`。
    4. 有意图但缺主体实体，或没有实体 → `no_anchor`。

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

    # 同名多标签（`腹痛` 同时是 Disease 和 Symptom）算一个实体：语义上只有一个
    if len({entity.name for entity in entities}) >= 2:
        return GateDecision(True, REASON_MULTI_ANCHOR, tuple(entities))

    if entities:
        return GateDecision(False, REASON_NO_GRAPH_INTENT, tuple(entities))
    return GateDecision(False, REASON_NO_ANCHOR, ())


def build_name_probe(name: str, names: Sequence[str]) -> GraphQuery:
    """构造「只知道实体名、不知道标签」的锚定探针。

    agent 的 `nl2cypher` 工具只从模型那里拿到实体名，没有标签；无标签 MATCH 会
    扫全库（33k 节点），实测 46 ms 冷 / 14–18 ms 热，相对一次生成（2–3 s）可忽略。

    Args:
        name: 实体标准名。
        names: 待校验的结果名称，最多取前 20 个。

    Returns:
        只读查询计划；`hit` 为命中的不同名称数。
    """
    rows = [item for item in names if item][:20]
    cypher = (
        "MATCH (a {name: $name})-[]-(x)\n"
        "WHERE x.name IN $rows\n"
        "RETURN count(DISTINCT x.name) AS hit"
    )
    return GraphQuery(
        cypher=prepare(cypher, limit=1),
        params={"name": name, "rows": rows},
        intent="ANCHOR_PROBE",
    )


def build_anchor_probe(anchor: Entity, names: Sequence[str]) -> GraphQuery:
    """构造锚定校验查询：结果里是否有节点沿一跳连回锚点。

    用 `count(DISTINCT x.name)` 而不是 `EXISTS`：返回值可以直接进日志与统计，
    实测 20 行结果集上 3–6 ms（建索引后）。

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
