"""由意图 + 实体生成确定性只读 Cypher。

职责：
- 根据意图元数据（IntentSpec）拼装关系查询或属性查询。
- 为「宜吃」「科室」等数据形态补齐 fallback 查询。

主要定义：
- 常量：EAT_FALLBACK_RELATION。
- 函数：build_query（对外入口）、build_count（截断时取真实总数）、build_cypher /
  _relation_match / _relation_cypher / _property_cypher / _relation_query / _property_query。

固定问答优先走模板，保证可预测、可测试；开放式/复杂问题才走 NL2Cypher（见 nl2cypher.py）。
"""

from __future__ import annotations

from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent, IntentSpec
from contexts.medical_qa.domain.model import Entity, GraphQuery

# 宜吃数据里 do_eat 与 recommand_eat 并存；优先 do_eat，为空时回退 recommand_eat
EAT_FALLBACK_RELATION = "recommand_eat"


def build_cypher(spec: IntentSpec, entity: Entity, limit: int = 20) -> str:
    """按意图元数据生成 Cypher 文本。

    Args:
        spec: 意图的图谱元数据。
        entity: 查询主体实体。
        limit: LIMIT 上限。

    Returns:
        通过只读校验并带 LIMIT 的 Cypher。

    Raises:
        ValueError: 意图既不是关系查询也不是属性查询。
    """
    if spec.kind == "relation":
        return _relation_cypher(spec, entity, limit)
    if spec.kind == "property":
        return _property_cypher(spec, entity, limit)
    raise ValueError(f"intent {spec.intent} has no graph query")


def _relation_match(spec: IntentSpec) -> tuple[str, str]:
    """生成关系查询的 MATCH 子句与目标名表达式。

    Args:
        spec: 关系型意图元数据。

    Returns:
        (MATCH 子句, 形如 `x.name` 的目标名表达式)。
    """
    assert spec.subject is not None and spec.obj is not None
    rels = "|".join(spec.relations)
    if spec.reverse:
        # 反向：从目标节点指回主体，例如 症状 ← 疾病
        return (
            f"MATCH (x:{spec.obj.value})-[:{rels}]->"
            f"(s:{spec.subject.value} {{name: $name}})",
            "x.name",
        )
    return (
        f"MATCH (d:{spec.subject.value} {{name: $name}})-[:{rels}]->"
        f"(x:{spec.obj.value})",
        "x.name",
    )


def _relation_cypher(spec: IntentSpec, entity: Entity, limit: int) -> str:
    """生成关系查询（支持反向）。

    Args:
        spec: 关系型意图元数据，subject 与 obj 均不为 None。
        entity: 主体实体。
        limit: LIMIT 上限。

    Returns:
        关系查询 Cypher。
    """
    match, name = _relation_match(spec)
    return prepare(f"{match}\nRETURN DISTINCT {name} AS name", limit=limit)


def build_count(intent: Intent, entity: Entity) -> GraphQuery | None:
    """构造「这套关系一共有多少条」的计数查询。

    截断探测用：列表只取了前 N 条时，回答里要能写出真实总数。

    Args:
        intent: 问答意图。
        entity: 查询主体实体。

    Returns:
        计数查询；意图不是关系型时返回 None。
    """
    spec = SPECS.get(intent)
    if spec is None or spec.kind != "relation":
        return None
    match, name = _relation_match(spec)
    return GraphQuery(
        cypher=prepare(f"{match}\nRETURN count(DISTINCT {name}) AS total", limit=1),
        params={"name": entity.name, "limit": 1},
        intent=intent.value,
    )


def _property_cypher(spec: IntentSpec, entity: Entity, limit: int) -> str:
    """生成属性查询（疾病描述、病因等）。

    Args:
        spec: 属性型意图元数据。
        entity: 主体实体。
        limit: LIMIT 上限。

    Returns:
        属性查询 Cypher。
    """
    assert spec.subject is not None
    props = ", ".join(f"d.{name} AS {name}" for name in spec.properties)
    cypher = (
        f"MATCH (d:{spec.subject.value} {{name: $name}})\n"
        f"RETURN d.name AS name, {props}"
    )
    return prepare(cypher, limit=limit)


def build_query(intent: Intent, entity: Entity, limit: int = 20) -> GraphQuery:
    """把意图与实体组装成可执行的查询计划。

    Args:
        intent: 问答意图。
        entity: 查询主体实体。
        limit: 结果行数上限。

    Returns:
        含 cypher、params 与可选 fallback 的 GraphQuery。

    Raises:
        ValueError: 意图不产生图谱查询。
    """
    spec = SPECS[intent]
    cypher = build_cypher(spec, entity, limit)
    params = {"name": entity.name, "limit": max(1, min(limit, 50))}

    # 数据形态不一致时补 fallback：宜吃回退推荐食谱、科室回退疾病属性
    fallback: GraphQuery | None = None
    if intent is Intent.DISEASE_DO_EAT:
        fallback = _relation_query("Disease", EAT_FALLBACK_RELATION, "Food", entity, limit)
    elif intent is Intent.FOOD_DO_EAT_DISEASE:
        fallback = _relation_query(
            "Disease", EAT_FALLBACK_RELATION, "Food", entity, limit, reverse=True
        )
    elif intent is Intent.DISEASE_DEPARTMENT:
        fallback = _property_query("Disease", "cure_department", entity, limit)

    return GraphQuery(
        cypher=cypher,
        params=params,
        intent=intent.value,
        fallback=fallback,
    )


def _relation_query(
    subject_label: str,
    relation: str,
    obj_label: str,
    entity: Entity,
    limit: int,
    reverse: bool = False,
) -> GraphQuery:
    """构造一条临时关系查询（用于 fallback）。

    Args:
        subject_label: 主体节点标签。
        relation: 关系类型。
        obj_label: 目标节点标签。
        entity: 查询主体实体。
        limit: 结果行数上限。
        reverse: 是否反向查询。

    Returns:
        查询计划。
    """
    if reverse:
        cypher = (
            f"MATCH (x:{subject_label})-[:{relation}]->"
            f"(s:{obj_label} {{name: $name}})\n"
            f"RETURN DISTINCT x.name AS name"
        )
    else:
        cypher = (
            f"MATCH (d:{subject_label} {{name: $name}})-[:{relation}]->"
            f"(x:{obj_label})\n"
            f"RETURN DISTINCT x.name AS name"
        )
    return GraphQuery(
        cypher=prepare(cypher, limit=limit),
        params={"name": entity.name, "limit": max(1, min(limit, 50))},
    )


def _property_query(label: str, prop: str, entity: Entity, limit: int) -> GraphQuery:
    """构造一条临时属性查询（用于 fallback）。

    Args:
        label: 节点标签。
        prop: 属性名。
        entity: 查询主体实体。
        limit: 结果行数上限。

    Returns:
        查询计划。
    """
    cypher = (
        f"MATCH (d:{label} {{name: $name}})\n"
        f"RETURN d.name AS name, d.{prop} AS {prop}"
    )
    return GraphQuery(
        cypher=prepare(cypher, limit=limit),
        params={"name": entity.name, "limit": max(1, min(limit, 50))},
    )
