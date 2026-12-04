"""多轮追问里的「翻页」请求：识别与参数推导。

职责：
- 判断一句短追问是不是「再列 N 个 / 还有吗」这类**翻页**请求。
- 从上一条已执行语句里推出下一页的 SKIP 与 LIMIT：
  上一页是 `SKIP 30 LIMIT 30`，下一页就是 `SKIP 60`，不需要额外存字段。

主要定义：
- 数据类：PageRequest。
- 函数：parse_page_request。
- 常量：DEFAULT_PAGE / MAX_PAGE。

设计意图：翻页不是新问题，是「同一查询换一页」。走改写会被改写成另一个问句，
方向一旦被改错，后面整条链（分类 → 生成 → 模板兜底）都会照着错的意图执行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contexts.medical_qa.domain.graph.validator import effective_limit, effective_skip

# 明确的翻页说法：出现这些词就不再当新问题处理。
# 2026-12-04 补了「再显示/再展示/再看」：实测「再显示5种药」不在词表里，被当成新问题，
# 生成式查询把 5 当成了 LIMIT，于是只取 5 条、还答「无法再列」。
_STRONG = re.compile(
    r"(再列|再给|再来|再多|再显示|再展示|再看|继续列|接着列|都列|全部列|"
    r"列\s*\d+\s*(?:个|条|种|项)|(?:显示|展示)\s*\d+\s*(?:个|条|种|项))"
)
# 只有整句就是一句「还有吗」才算；否则「还有点头晕呢」这种会被误判
_WEAK = re.compile(r"^(?:还有(?:吗|呢|么|别的吗)|更多(?:吗|呢)?|再多点)[？?。！!]*$")
_COUNT = re.compile(r"(\d+)\s*(?:个|条|种|项)")

DEFAULT_PAGE = 30
MAX_PAGE = 100
# 翻页请求都很短；超过这个长度说明用户其实在问别的
MAX_REQUEST_CHARS = 20


@dataclass(frozen=True, slots=True)
class PageRequest:
    """一次翻页的取值区间。

    Attributes:
        offset: SKIP 的条数（已看过多少条）。
        limit: 本页最多取多少条。
    """

    offset: int
    limit: int


def parse_page_request(text: str, previous_cypher: str | None) -> PageRequest | None:
    """把一句追问解析成翻页请求。

    Args:
        text: 用户本轮原始问题。
        previous_cypher: 上一轮实际执行的语句；为空说明没有可复用的查询，不能翻页。

    Returns:
        翻页请求；不是翻页、或上一轮没有语句时返回 None。
    """
    if not previous_cypher:
        return None
    body = (text or "").strip()
    if not body or len(body) > MAX_REQUEST_CHARS:
        return None
    if not (_STRONG.search(body) or _WEAK.match(body)):
        return None

    previous_limit = effective_limit(previous_cypher) or DEFAULT_PAGE
    previous_skip = effective_skip(previous_cypher) or 0
    count = _COUNT.search(body)
    limit = int(count.group(1)) if count else previous_limit
    limit = max(1, min(limit, MAX_PAGE))
    return PageRequest(offset=previous_skip + previous_limit, limit=limit)
