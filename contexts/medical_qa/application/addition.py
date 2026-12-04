"""多轮叠加：「再加上发烧」这类追问，把上一轮的问题和新条件拼成一句新问题。

职责：
- 识别「加上 / 再加 / 同时有 / 还要有 / 还有 X」这种叠加句式。
- 拼出完整问句，交给下游整条链路重跑；不改写、不猜测上一轮问的是什么。

主要定义：
- 数据类：AdditionRequest。
- 函数：parse_addition、combine。

设计取舍（docs/08 §13.18）：
- 和翻页同层处理：这类短句的信息全在上一句里，交给模型改写是拿不确定性换零收益
  （「再列出30种」被改写翻车的教训）。
- 只拼问句，不在服务端存会话状态：历史里上一轮的原文已经是完整的，拼一次就够，
  每次叠加自然累积。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 一次叠加最多看多长的句子：再长就不是「加一个条件」，而是新问题
MAX_REQUEST_CHARS = 20
# 条件本身最多这么长，避免把「再加上他刚才说的那个病呢」整句当条件
MAX_TERM_CHARS = 20

_ADDITION = re.compile(
    r"^(?:那|那么|然后)?\s*(?:再|又)?\s*"
    r"(?:加上|加一个|加个|再加|同时有|同时也要有|还要有|还有|再增加)\s*"
    r"(?P<term>.+?)\s*(?:呢|吗|吧|啊)?\s*[？?。！!]*$"
)


@dataclass(frozen=True, slots=True)
class AdditionRequest:
    """一次叠加请求。

    Attributes:
        term: 新加的条件（原样，未归一化）。
        question: 拼好的完整问句，交给下游重跑。
    """

    term: str
    question: str


def parse_addition(text: str, previous: str | None) -> AdditionRequest | None:
    """判断这句话是不是「在上一轮基础上再加一个条件」。

    Args:
        text: 用户本轮输入。
        previous: 上一轮用户问句；没有上文时传 None。

    Returns:
        叠加请求；不是叠加句、或没有上一轮可叠加时返回 None。
    """
    if not previous or not previous.strip():
        return None
    candidate = (text or "").strip()
    if not candidate or len(candidate) > MAX_REQUEST_CHARS:
        return None
    match = _ADDITION.match(candidate)
    if match is None:
        return None
    term = match.group("term").strip()
    if not term or len(term) > MAX_TERM_CHARS or any(char in term for char in "？?。！!"):
        return None
    return AdditionRequest(term=term, question=combine(previous, term))


def combine(previous: str, term: str) -> str:
    """把上一轮问句和新条件拼成一句完整问题。

    Args:
        previous: 上一轮用户问句（已经包含更早的叠加条件）。
        term: 新加的条件。

    Returns:
        形如「哪些病的症状是腹痛，同时也要有发烧」的问句。
    """
    base = (previous or "").strip().rstrip("？?。！!，, ")
    return f"{base}，同时也要有{term}"
