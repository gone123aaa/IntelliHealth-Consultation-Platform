"""多轮上下文：判断要不要改写、把上文整理成提示词片段。

职责：
- 依据「有没有上文 + 问题像不像追问」决定是否调用模型改写问句。
- 把最近几轮对话压成一段可塞进提示词的上文。
- 改写失败时退回原问题：多轮是增强，不能让主流程失败。

主要定义：
- 常量：TRANSCRIPT_MAX_TURNS。
- 函数：needs_rewrite / transcript / rewrite_question。

约束：本模块只依赖端口（LLMPort），不 import 任何 SDK。
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from contexts.medical_qa.domain.ports import LLMPort

logger = logging.getLogger(__name__)

# 提示词里保留的轮数：助手回答可能很长，多了会挤占检索片段的预算
TRANSCRIPT_MAX_TURNS = 3

# 追问信号：代词、指代、承接词。命中任一就认为「脱离上文读不懂」
_FOLLOW_UP = re.compile(r"(它|他|她|这个|那个|这种|那种|该药|上述|前面|还有|另外|那么|呢|吗|好不好|怎么办)")

REWRITE_SYSTEM = (
    "你是问句改写器。结合对话上文，把用户的新问题改写成一句**独立、完整**的问题。"
    "要求：保留原意与所有实体；补全省略的主语或宾语；不要回答问题，不要解释；"
    "如果新问题本身已经完整，就原样输出。只输出这一句。"
)


def needs_rewrite(question: str, history: Sequence[tuple[str, str]]) -> bool:
    """判断新问题是否需要结合上文改写。

    两个条件同时成立才改写：有上文，且问题本身读不出对象
    （太短，或含「它 / 这个 / 还有 / 呢」这类承接词）。

    Args:
        question: 用户本轮原始问题。
        history: 之前的对话轮次，`(role, text)`，按时间正序。

    Returns:
        True 表示应当改写。
    """
    if not history:
        return False
    text = (question or "").strip()
    if len(text) <= 12:
        return True
    return bool(_FOLLOW_UP.search(text))


def transcript(history: Sequence[tuple[str, str]], *, limit: int = TRANSCRIPT_MAX_TURNS) -> str:
    """把最近几轮对话整理成提示词片段。

    Args:
        history: 之前的对话轮次，`(role, text)`，按时间正序。
        limit: 保留的轮数。

    Returns:
        `用户：…\\n助手：…` 形式的多行文本；没有历史时返回空串。
    """
    if not history:
        return ""
    recent = list(history)[-limit * 2 :]
    lines: list[str] = []
    for role, text in recent:
        speaker = "用户" if role == "user" else "助手"
        body = " ".join((text or "").split())
        if len(body) > 160:
            body = body[:160] + "…"
        lines.append(f"{speaker}：{body}")
    return "\n".join(lines)


def rewrite_question(
    llm: LLMPort | None,
    question: str,
    history: Sequence[tuple[str, str]],
) -> str:
    """结合上文把问题改写成独立问句。

    Args:
        llm: 语言模型端口；None 或调用失败时返回原问题。
        question: 本轮原始问题。
        history: 之前的对话轮次。

    Returns:
        改写后的问题；失败时退回原文。
    """
    if llm is None or not getattr(llm, "available", False):
        return question
    context = transcript(history)
    if not context:
        return question
    user = f"【上文】\n{context}\n\n【新问题】{question}"
    try:
        rewritten = llm.complete(REWRITE_SYSTEM, user, temperature=0.0).strip()
    except Exception as exc:  # 改写失败不影响回答，退回原问题
        logger.warning("question rewrite failed: %s", type(exc).__name__)
        return question
    rewritten = " ".join(rewritten.split())
    # 模型偶尔会写一句解释或带引号：过长或空都视为失败
    if not rewritten or len(rewritten) > 200:
        return question
    return rewritten
