"""长文本回答压缩：图谱属性（病因/预防/描述）动辄数千字，按需求 NFR-PERF-03 压到可读长度。

职责：
- 判断是否需要压缩；需要时优先调用 LLM 概括。
- LLM 不可用、调用失败或结果异常时，回退为截断，保证主流程不受影响。

主要定义：
- 常量：SUMMARY_THRESHOLD / SUMMARY_TARGET_CHARS / SUMMARY_SYSTEM。
- 函数：should_summarize / truncate / summarize_or_truncate。
"""

from __future__ import annotations

from contexts.medical_qa.domain.ports import LLMPort

SUMMARY_THRESHOLD = 500
SUMMARY_TARGET_CHARS = 320

# 概括提示词：只允许使用原文信息，禁止诊断/处方式结论
SUMMARY_SYSTEM = """你是大健康信息编辑。请把给定的知识库原文概括成 3-5 句中文，要求：
1. 只使用原文中出现的信息，不得补充、推测或改写数字与禁忌；
2. 不使用“确诊/处方/必须吃药”等结论性表述，必要时提示“具体请咨询专业人士”；
3. 语言通俗、分句清晰，不使用 Markdown 列表，总长度不超过 300 字；
4. 直接输出概括正文，不要复述原文标题，不要加“根据资料”之外的前缀。
"""


def should_summarize(text: str, threshold: int = SUMMARY_THRESHOLD) -> bool:
    """判断文本是否超过压缩阈值。

    Args:
        text: 待判断文本。
        threshold: 字符阈值。

    Returns:
        True 表示需要压缩。
    """
    return len(text) > threshold


def truncate(text: str, limit: int = SUMMARY_THRESHOLD) -> str:
    """把过长文本截断到指定长度并加提示。

    Args:
        text: 原始文本。
        limit: 保留的最大字符数。

    Returns:
        未超长时原样返回；超长时截断并追加「（内容较长，已截取关键部分）」。
    """
    if len(text) <= limit:
        return text
    return text[:limit].rstrip("，。、；,.;：:") + "……（内容较长，已截取关键部分）"


def summarize_or_truncate(
    llm: LLMPort | None,
    question: str,
    text: str,
    *,
    threshold: int = SUMMARY_THRESHOLD,
) -> str:
    """按「LLM 概括 → 截断」的优先级压缩长文本。

    Args:
        llm: 大模型端口，None 表示不可用。
        question: 用户原始问题，供概括时对齐重点。
        text: 待压缩的回答文本。
        threshold: 触发压缩的字符阈值。

    Returns:
        概括文本或截断文本；未超阈值时原样返回。
    """
    if not should_summarize(text, threshold):
        return text
    if llm is None or not getattr(llm, "available", False):
        return truncate(text, threshold)

    user = f"用户问题：{question}\n\n知识库原文：\n{text}"
    try:
        summary = llm.complete(SUMMARY_SYSTEM, user, temperature=0.2).strip()
    except Exception:
        # 概括失败不得影响主流程，直接退化为截断
        return truncate(text, threshold)
    if len(summary) < 10:
        return truncate(text, threshold)
    return summary if len(summary) <= len(text) else truncate(text, threshold)
