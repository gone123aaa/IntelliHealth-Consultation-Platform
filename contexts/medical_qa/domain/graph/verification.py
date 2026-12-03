"""执行前验证：结构白名单、参数化约束与返回列检查。

职责：
- 在 `Neo4jGraph.execute` 之前，用图谱真实结构挡住大模型编造的标签、关系与属性。
- 禁止把实体名写成字符串字面量（必须走 `$name` 参数）。
- 要求返回列里存在可展示的 `name` / `title`，否则回答无法组织。

主要定义：
- 正则：标签、关系、字面量实体名、返回列别名。
- 函数：extract_names（抽取标签与关系）、verify_schema（一次性做完 V3/V5/V6）、
  verify_edges（V7 边方向）、verify_properties（V8 属性归属）。

与 `validator.py` 的分工：validator 管「只读/单语句/LIMIT」（V1/V4），本模块管
「结构与形状」（V3/V5/V6/V7/V8），两者都在执行前跑，互不替代。

设计取舍：V5 用启发式而非完整解析——宁可漏检，不可误杀。
误杀一个合法查询的代价（用户看到"无法回答"）高于漏检（V1/V3 已挡住写入与幻觉）。
"""

from __future__ import annotations

import re

from contexts.medical_qa.domain.errors import InvalidQueryError
from contexts.medical_qa.domain.model import GraphSchema

# (d:Disease)、(:Disease) 里的标签；标签允许中文（Neo4j 支持 Unicode 标识符）
_LABEL = re.compile(r"\(\s*(?:[^\W\d]\w*)?\s*:\s*([^\W\d]\w*)")
# [r:has_symptom]、[:has_symptom] 里的关系类型
_RELATION = re.compile(r"\[\s*(?:[^\W\d]\w*)?\s*:\s*([^\W\d]\w*)")
# {name: "高血压"} —— 实体名被写成字面量，绕过参数化
_LITERAL_NAME = re.compile(r"\{\s*name\s*:\s*[\"']")
# 返回列里必须有一个可展示字段
_DISPLAY_COLUMN = re.compile(r"\bAS\s+(?:name|title)\b", re.IGNORECASE)
# (a)-[:rel]->(b)：左节点、关系、右节点
_EDGE_OUT = re.compile(
    r"\(\s*(?P<l>[^()]*?)\s*\)\s*-\s*\[\s*(?:[^\W\d]\w*\s*)?:?\s*"
    r"(?P<rel>[^\W\d]\w*)[^\]]*\]\s*->\s*\(\s*(?P<r>[^()]*?)\s*\)"
)
# (a)<-[:rel]-(b)：方向相反，关系仍是从右指向左
_EDGE_IN = re.compile(
    r"\(\s*(?P<l>[^()]*?)\s*\)\s*<-\s*\[\s*(?:[^\W\d]\w*\s*)?:?\s*"
    r"(?P<rel>[^\W\d]\w*)[^\]]*\]\s*-\s*\(\s*(?P<r>[^()]*?)\s*\)"
)
# 节点文本（`d:Disease {name: $name}`）里的标签
_LABEL_IN_NODE = re.compile(r":\s*([^\W\d]\w*)")
# `d.desc` 这类属性引用
_VAR_DOT_PROP = re.compile(r"\b([^\W\d]\w*)\.([^\W\d]\w*)\b")


def extract_names(cypher: str) -> tuple[set[str], set[str]]:
    """抽取语句中出现的标签与关系类型。

    Args:
        cypher: 待检查的语句。

    Returns:
        (标签集合, 关系集合)；都可能是空集合。
    """
    labels = {match.group(1) for match in _LABEL.finditer(cypher)}
    relations = {match.group(1) for match in _RELATION.finditer(cypher)}
    return labels, relations


def verify_schema(
    cypher: str,
    schema: GraphSchema,
    *,
    require_display_column: bool = True,
) -> None:
    """对语句做结构层面的执行前验证（V3 / V5 / V6）。

    Args:
        cypher: 已通过只读校验的语句。
        schema: 图谱结构白名单；`labels` 为空表示结构未知，此时跳过 V3。
        require_display_column: 是否要求存在 `AS name` / `AS title`。

    Raises:
        InvalidQueryError: 使用了白名单外的标签/关系、把实体名写成字面量，
            或缺少可展示的返回列。
    """
    if _LITERAL_NAME.search(cypher):
        raise InvalidQueryError("entity name must be passed as $name, not a string literal")

    if require_display_column and not _DISPLAY_COLUMN.search(cypher):
        raise InvalidQueryError("cypher must return a column aliased as name or title")

    # 结构未知时放行：可用性优先，调用方会记 notes
    if not schema.labels:
        return

    labels, relations = extract_names(cypher)
    unknown_labels = sorted(name for name in labels if name not in schema.labels)
    if unknown_labels:
        raise InvalidQueryError(f"unknown label(s): {', '.join(unknown_labels)}")
    unknown_relations = sorted(name for name in relations if name not in schema.relations)
    if unknown_relations:
        raise InvalidQueryError(f"unknown relation(s): {', '.join(unknown_relations)}")

    verify_edges(cypher, schema)
    verify_properties(cypher, schema)


def verify_edges(cypher: str, schema: GraphSchema) -> None:
    """校验关系两端标签的组合与方向（V7）。

    只检查两端都写了标签的边；任一端是裸别名就判不了方向，放行（宁可漏检，不可误杀）。

    Args:
        cypher: 已通过标签/关系白名单的语句。
        schema: 图谱结构白名单；`edges` 为空表示不校验方向。

    Raises:
        InvalidQueryError: 出现了声明里没有的 (左标签, 关系, 右标签)。
    """
    if not schema.edges:
        return
    for pattern, flip in ((_EDGE_OUT, False), (_EDGE_IN, True)):
        for match in pattern.finditer(cypher):
            left = _node_label(match.group("l"))
            right = _node_label(match.group("r"))
            if flip:
                left, right = right, left
            if not left or not right:
                continue
            relation = match.group("rel")
            if (left, relation, right) not in schema.edges:
                raise InvalidQueryError(
                    f"edge not allowed: ({left})-[:{relation}]->({right})"
                )


def verify_properties(cypher: str, schema: GraphSchema) -> None:
    """校验 `别名.属性` 的属性确实属于该别名的标签（V8）。

    别名没有标签、或标签不在声明里时跳过：判不了就放行。

    Args:
        cypher: 已通过标签白名单的语句。
        schema: 图谱结构白名单；`node_properties` 为空表示不校验属性归属。

    Raises:
        InvalidQueryError: 用了该标签上不存在的属性（例如 `d.主治`）。
    """
    if not schema.node_properties:
        return
    owners = _var_labels(cypher)
    for var, prop in _VAR_DOT_PROP.findall(cypher):
        label = owners.get(var)
        if label is None:
            continue
        allowed = schema.node_properties.get(label)
        if allowed is None:
            continue
        if prop not in allowed:
            raise InvalidQueryError(f"property not allowed: {label}.{prop}")


def _node_label(node: str) -> str | None:
    """从 `d:Disease {name: $name}` 这类节点文本里取标签。

    Args:
        node: 括号内的节点文本（不含括号）。

    Returns:
        标签名；没写标签时返回 None。
    """
    match = _LABEL_IN_NODE.search(node)
    return match.group(1) if match else None


def _var_labels(cypher: str) -> dict[str, str]:
    """收集 `(d:Disease)` 这种「别名 → 标签」的映射。

    Args:
        cypher: 待检查的语句。

    Returns:
        别名到标签的字典；同一别名重复出现时以第一次为准。
    """
    owners: dict[str, str] = {}
    for var, label in re.findall(r"\(\s*([^\W\d]\w*)\s*:+\s*([^\W\d]\w*)", cypher):
        owners.setdefault(var, label)
    return owners
