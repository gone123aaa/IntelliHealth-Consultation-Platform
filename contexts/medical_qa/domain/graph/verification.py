"""执行前验证：结构白名单、参数化约束与返回列检查。

职责：
- 在 `Neo4jGraph.execute` 之前，用图谱真实结构挡住大模型编造的标签、关系与属性。
- 禁止把实体名写成字符串字面量（必须走 `$name` 参数）。
- 要求返回列里存在可展示的 `name` / `title`，否则回答无法组织。

主要定义：
- 正则：标签、关系、字面量实体名、返回列别名。
- 函数：extract_names（抽取标签与关系）、verify_schema（一次性做完 V3/V5/V6）。

与 `validator.py` 的分工：validator 管「只读/单语句/LIMIT」（V1/V4），本模块管
「结构与形状」（V3/V5/V6），两者都在执行前跑，互不替代。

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
