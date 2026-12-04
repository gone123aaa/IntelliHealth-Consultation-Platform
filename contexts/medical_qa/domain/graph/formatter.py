"""把图谱查询结果组织成用户可读的自然语言回答。

职责：
- 关系结果转成「列举式」中文句子，属性结果转成「说明式」中文句子。
- 控制单次回答的信息量（条数上限、字符上限），空结果转为依据不足。

主要定义：
- 常量：MAX_ITEMS / MAX_PROPERTY_CHARS。
- 函数：format_answer（对外入口）、relation_sentence（生成路径按意图组句）、
  _clean / _clip / _join / _empty / _property_text / _relation_text。

原则（需求 10.3/14.5）：不虚构、不复述查询语句、控制篇幅。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent, IntentSpec
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    Entity,
    Evidence,
    EvidenceKind,
    GraphResult,
    Route,
)

MAX_ITEMS = 12
# 「有哪些」这类关系型问题，用户是真的会逐条看的：放宽到 30。
# 属性型（病因/预防这类整段文本）仍然按 12 条/700 字的篇幅控制。
LONG_LIST_ITEMS = 30
MAX_PROPERTY_CHARS = 700


def display_limit(spec: IntentSpec) -> int:
    """按意图类型给出列表展示上限。

    Args:
        spec: 意图元数据。

    Returns:
        关系型意图返回 `LONG_LIST_ITEMS`，其余返回 `MAX_ITEMS`。
    """
    return LONG_LIST_ITEMS if spec.kind == "relation" else MAX_ITEMS


def _clean(value: Any) -> str:
    """把单个属性值统一成可展示字符串。

    Args:
        value: 任意属性值，可能是 None、列表或标量。

    Returns:
        列表以「、」连接；None 返回空串；其他类型转字符串并去空白。
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [str(v).strip() for v in value if str(v).strip()]
        return "、".join(parts)
    text = str(value).strip()
    return text


def _clip(text: str, limit: int = MAX_PROPERTY_CHARS) -> str:
    """截断过长文本并补省略号。

    Args:
        text: 原始文本。
        limit: 保留的最大字符数。

    Returns:
        未超长时原样返回；超长时截断并追加「……」。
    """
    if len(text) <= limit:
        return text
    return text[:limit].rstrip("，。、；,.;") + "……"


def _join(items: Sequence[str], max_items: int = MAX_ITEMS) -> str:
    """把名称列表拼成顿号分隔的展示串。

    Args:
        items: 名称序列，空串会被过滤。
        max_items: 最多展示的条数。

    Returns:
        展示串；超过上限时追加「等 N 项」。
    """
    values = [item for item in items if item]
    head = values[:max_items]
    text = "、".join(head)
    if len(values) > max_items:
        text += f" 等 {len(values)} 项"
    return text


def _empty(entity: Entity, intent: Intent) -> Answer:
    """构造「没有查到相关信息」的回答。

    Args:
        entity: 查询主体。
        intent: 查询意图。

    Returns:
        状态为 insufficient 的 Answer，并附带图谱证据。
    """
    spec = SPECS[intent]
    return Answer(
        text=f"暂时没有找到「{entity.name}」的{spec.label_cn}相关信息。",
        status=AnswerStatus.INSUFFICIENT,
        intent=intent.value,
        route=Route.GRAPH,
        evidence=(Evidence(kind=EvidenceKind.GRAPH, title=entity.name, detail=spec.label_cn),),
    )


def format_answer(
    intent: Intent,
    entity: Entity,
    result: GraphResult,
    *,
    max_items: int | None = None,
    total: int | None = None,
) -> Answer:
    """把图谱结果格式化为自然语言回答。

    Args:
        intent: 查询意图，决定使用关系模板还是属性模板。
        entity: 查询主体实体。
        result: 图谱查询结果。
        max_items: 关系结果最多展示的条数；None 表示按意图类型取默认值
            （关系型 30、属性型 12）。
        total: 这套关系的真实总条数（截断时由调用方另查）；None 表示未知。

    Returns:
        状态为 ok 的 Answer；结果为空或属性为空时返回 insufficient。
    """
    spec = SPECS[intent]
    if max_items is None:
        max_items = display_limit(spec)
    if result.empty:
        return _empty(entity, intent)

    detail = f"{spec.label_cn}（知识图谱）"

    if spec.kind == "property":
        row: Mapping[str, Any] = result.rows[0]
        prop = spec.properties[0] if spec.properties else ""
        value = _clean(row.get(prop))
        if not value:
            return _empty(entity, intent)
        text = _property_text(intent, entity.name, value)
    else:
        names = [_clean(row.get("name")) for row in result.rows]
        names = [name for name in names if name]
        if not names:
            return _empty(entity, intent)
        text = _relation_text(intent, entity.name, _join(names, max_items))
        if total is not None and total > len(names):
            # 取数上限截断了结果：必须写出真实总数，否则「只列了 30 条」会被读成「只有 30 条」
            text = f"{text.rstrip('。')}（图谱里共 {total} 种，这里列出前 {len(names)} 种）。"
            detail = f"{spec.label_cn}（知识图谱，共 {total} 种）"

    return Answer(
        text=text,
        status=AnswerStatus.OK,
        intent=intent.value,
        route=Route.GRAPH,
        evidence=(
            Evidence(kind=EvidenceKind.GRAPH, title=entity.name, detail=detail),
        ),
    )


def relation_sentence(intent: Intent, name: str, items: str) -> str | None:
    """按意图给出一句关系型结论（生成路径复用同一条句式）。

    Args:
        intent: 主意图。
        name: 查询主体实体名。
        items: 已用「、」拼接好的结果列表。

    Returns:
        中文句子；意图不存在或不是关系型时返回 None，由调用方退回通用句式。
    """
    spec = SPECS.get(intent)
    if spec is None or spec.kind != "relation":
        return None
    return _relation_text(intent, name, items)


def _property_text(intent: Intent, name: str, value: str) -> str:
    """按意图选择属性类回答的句式。

    Args:
        intent: 属性型意图。
        name: 实体名称。
        value: 属性值（已清洗）。

    Returns:
        中文回答句子。
    """
    value = _clip(value)
    if intent is Intent.DISEASE_DESC:
        return f"{name}：{value}"
    if intent is Intent.DISEASE_CAUSE:
        return f"{name}的常见相关因素：{value}"
    if intent is Intent.DISEASE_PREVENT:
        return f"{name}的日常预防建议：{value}"
    if intent is Intent.DISEASE_CURE_LASTTIME:
        return f"{name}的调理周期通常为：{value}"
    if intent is Intent.DISEASE_CURE_WAY:
        return f"{name}的常见处理方式包括：{value}"
    if intent is Intent.DISEASE_CURE_PROB:
        return f"{name}的恢复情况参考：{value}"
    if intent is Intent.DISEASE_EASY_GET:
        return f"{name}需要留意的人群：{value}"
    # 兜底：其他属性意图统一使用中文标签
    return f"{name}的{SPECS[intent].label_cn}：{value}"


def _relation_text(intent: Intent, name: str, items: str) -> str:
    """按意图选择关系类回答的句式。

    Args:
        intent: 关系型意图。
        name: 实体名称。
        items: 已拼接好的结果列表文本。

    Returns:
        中文回答句子。
    """
    if intent is Intent.DISEASE_SYMPTOM:
        return f"{name}的常见症状包括：{items}。"
    if intent is Intent.SYMPTOM_DISEASE:
        return f"出现「{name}」时，可能与以下健康问题相关：{items}。"
    if intent is Intent.DISEASE_COMPLICATION:
        return f"{name}可能伴随以下健康问题：{items}。"
    if intent is Intent.DISEASE_NO_EAT:
        return f"{name}患者建议避免或少吃：{items}。"
    if intent is Intent.DISEASE_DO_EAT:
        return f"{name}患者适合食用：{items}。"
    if intent is Intent.FOOD_NO_EAT_DISEASE:
        return f"「{name}」不适合以下健康问题人群食用：{items}。"
    if intent is Intent.FOOD_DO_EAT_DISEASE:
        return f"「{name}」较适合以下健康问题人群食用：{items}。"
    if intent is Intent.DISEASE_DRUG:
        return f"{name}的常见用药参考：{items}（具体用药请遵医嘱）。"
    if intent is Intent.DRUG_DISEASE:
        return f"「{name}」常用于以下健康问题：{items}（具体用药请遵医嘱）。"
    if intent is Intent.DISEASE_CHECK:
        return f"{name}常用的检查项目包括：{items}。"
    if intent is Intent.CHECK_DISEASE:
        return f"「{name}」常与以下健康问题相关：{items}。"
    if intent is Intent.DISEASE_DEPARTMENT:
        return f"{name}的就诊科室：{items}。"
    if intent is Intent.DEPARTMENT_DISEASE:
        return f"「{name}」主要处理：{items}。"
    if intent is Intent.DRUG_PRODUCER:
        return f"「{name}」的生产厂商包括：{items}。"
    # 兜底：新增意图未单独写句式时仍能输出
    return f"{name}的{SPECS[intent].label_cn}：{items}。"
