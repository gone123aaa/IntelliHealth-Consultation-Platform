"""Cypher 只读校验与 LIMIT 约束。

职责：
- 作为问答链路最后一道安全防线：拒绝写操作、多语句、注释与危险过程调用。
- 统一为查询追加或收窄 LIMIT，避免一次拉取过多数据。

主要定义：
- 常量：MAX_LIMIT 与三条校验正则。
- 函数：validate（只读校验）、apply_limit（LIMIT 约束）、set_limit（改写 LIMIT）、prepare（校验 + 约束）。

安全要求（需求 13.1/13.2）：问答场景只允许查询，用户输入绝不能变成写操作。
即使 NL2Cypher 被提示词注入，也必须在这里被拦下。
"""

from __future__ import annotations

import re

from contexts.medical_qa.domain.errors import InvalidQueryError, UnsafeQueryError

MAX_LIMIT = 50

# 写操作、DDL、过程调用、多库/模式相关关键字：命中即判定为不安全
_FORBIDDEN = re.compile(
    r"\b(create|merge|delete|detach|set|remove|drop|load\s+csv|call|apoc|grant|revoke"
    r"|alter|constraint|transaction|foreach|periodic|dbms|db\.|schema|index\s+on)\b",
    re.IGNORECASE,
)
# 查询必须以只读子句开头
_ALLOWED_START = re.compile(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|RETURN|UNWIND)\b", re.IGNORECASE)
_RETURN = re.compile(r"\bRETURN\b", re.IGNORECASE)
_LIMIT_NUM = re.compile(r"\bLIMIT\s+(\d+)", re.IGNORECASE)
_SKIP_NUM = re.compile(r"\bSKIP\s+(\d+)", re.IGNORECASE)
# 尾部可选的 ORDER BY / SKIP / LIMIT：翻页前先整段剥掉再重新拼
_TAIL_CLAUSES = re.compile(
    r"(?:\s+ORDER\s+BY\s+.*)?(?:\s+SKIP\s+\d+)?(?:\s+LIMIT\s+\d+)?\s*$",
    re.IGNORECASE,
)


def validate(cypher: str) -> str:
    """校验 Cypher 是否为单条只读查询。

    Args:
        cypher: 待校验的 Cypher 文本，允许末尾带一个分号。

    Returns:
        去掉首尾空白与尾部分号后的语句。

    Raises:
        InvalidQueryError: 语句为空、不以只读子句开头或缺少 RETURN。
        UnsafeQueryError: 包含多语句、注释或任何写操作/危险关键字。
    """
    if not isinstance(cypher, str) or not cypher.strip():
        raise InvalidQueryError("empty cypher")

    body = cypher.strip().rstrip(";").strip()
    if ";" in body:
        raise UnsafeQueryError("multiple statements are not allowed")
    if "//" in body or "/*" in body or "*/" in body:
        raise UnsafeQueryError("comments are not allowed")

    # 先查危险关键字，再查结构，保证写操作一律归类为 Unsafe
    match = _FORBIDDEN.search(body)
    if match:
        raise UnsafeQueryError(f"forbidden keyword: {match.group(0)}")

    if not _ALLOWED_START.search(body):
        raise InvalidQueryError("cypher must start with MATCH/WITH/RETURN")
    if not _RETURN.search(body):
        raise InvalidQueryError("cypher must contain RETURN")

    return body


def apply_limit(cypher: str, limit: int = 20, max_limit: int = MAX_LIMIT) -> str:
    """为语句追加或收窄 LIMIT。

    Args:
        cypher: 已通过校验的 Cypher 文本。
        limit: 语句缺少 LIMIT 时追加的行数上限。
        max_limit: 允许的最大行数；已有 LIMIT 超过该值时会被收窄。

    Returns:
        处理后的 Cypher 文本。
    """
    limit = max(1, min(int(limit), max_limit))
    match = _LIMIT_NUM.search(cypher)
    if match:
        current = int(match.group(1))
        # 已有显式 LIMIT 时不覆盖小值，只收窄超限的大值
        if current > max_limit:
            return _LIMIT_NUM.sub(f"LIMIT {max_limit}", cypher, count=1)
        return cypher
    return f"{cypher}\nLIMIT {limit}"


def set_limit(cypher: str, limit: int, max_limit: int = MAX_LIMIT) -> str:
    """把语句的 LIMIT 直接改成指定值（截断探测用）。

    与 `apply_limit` 的区别：这里**覆盖**已有 LIMIT，而不是「只收窄更大的」。

    Args:
        cypher: 待改写的语句。
        limit: 新的行数上限。
        max_limit: 允许的最大行数。

    Returns:
        带新 LIMIT 的语句。
    """
    limit = max(1, min(int(limit), max_limit))
    if _LIMIT_NUM.search(cypher):
        return _LIMIT_NUM.sub(f"LIMIT {limit}", cypher, count=1)
    return f"{cypher}\nLIMIT {limit}"


def effective_limit(cypher: str) -> int | None:
    """读出语句里显式写的 LIMIT 值。

    截断探测要用它判断「取到的行数是不是正好等于上限」——模型经常自己写 LIMIT 20，
    比调用方的上限还小。

    Args:
        cypher: 待检查的语句。

    Returns:
        显式 LIMIT 的数字；没写 LIMIT 时返回 None。
    """
    match = _LIMIT_NUM.search(cypher)
    return int(match.group(1)) if match else None


def effective_skip(cypher: str) -> int | None:
    """读出语句里显式写的 SKIP 值。

    翻页要用它算下一页的偏移：上一页 `SKIP 30 LIMIT 30`，下一页从 60 开始。

    Args:
        cypher: 待检查的语句。

    Returns:
        显式 SKIP 的数字；没写 SKIP 时返回 None。
    """
    match = _SKIP_NUM.search(cypher)
    return int(match.group(1)) if match else None


def page(cypher: str, offset: int, limit: int, max_limit: int = MAX_LIMIT) -> str:
    """把语句改成第 N 页：保证有 `ORDER BY name`，且 SKIP 排在 LIMIT 前面。

    分页语句来自上一轮已执行过的查询，这里先剥掉尾部的 ORDER BY / SKIP / LIMIT
    再重新拼——否则 `LIMIT 30` 后面追加 SKIP 会变成非法语句。

    Args:
        cypher: 上一轮执行的语句。
        offset: 跳过多少条。
        limit: 本页取多少条。
        max_limit: 允许的最大条数。

    Returns:
        可执行的翻页语句。

    Raises:
        InvalidQueryError: 语句未通过只读校验，或剥完子句后为空。
    """
    body = _TAIL_CLAUSES.sub("", validate(cypher)).rstrip()
    if not body:
        raise InvalidQueryError("empty cypher after stripping tail clauses")
    offset = max(0, int(offset))
    limit = max(1, min(int(limit), max_limit))
    # 排序用返回列的别名（契约要求 AS name）：不依赖上一轮写成什么变量名，
    # 也让「第 31–60 条」这种说法在多次请求之间对得上
    return f"{body}\nORDER BY name\nSKIP {offset}\nLIMIT {limit}"


def prepare(cypher: str, limit: int = 20, max_limit: int = MAX_LIMIT) -> str:
    """校验并施加 LIMIT 约束，是执行前的统一入口。

    Args:
        cypher: 待执行的 Cypher 文本。
        limit: 缺省 LIMIT 值。
        max_limit: 允许的最大行数。

    Returns:
        可安全执行的 Cypher 文本。

    Raises:
        InvalidQueryError: 语句结构非法。
        UnsafeQueryError: 语句包含写操作或多语句等危险内容。
    """
    return apply_limit(validate(cypher), limit=limit, max_limit=max_limit)
