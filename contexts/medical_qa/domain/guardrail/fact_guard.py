"""回答依据检查（需求 FR-023、12.5）。

职责：
- 不依赖模型，用中文二元组覆盖率判断回答中的每句话能否被检索资料支持。
- 检查失败本身不阻断回答，但绝不会声称“已核实”。

主要定义：
- 数据类：GroundingReport。
- 函数：_bigrams（二元组切分）、check_grounding（覆盖率检查）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

_SENTENCE = re.compile(r"[^。！？!?；;\n]{6,}[。！？!?；;]?")


@dataclass(slots=True)
class GroundingReport:
    """依据检查结果。

    Attributes:
        covered_ratio: 各句覆盖率均值，0~1。
        unsupported: 覆盖率低于阈值的句子。
        note: 需要提示用户时的话术；无需提示为 None。
    """

    covered_ratio: float = 1.0
    unsupported: list[str] = field(default_factory=list)
    note: str | None = None


def _bigrams(text: str) -> set[str]:
    """把文本切成相邻两字的集合（忽略空白）。

    Args:
        text: 待切分文本。

    Returns:
        二元组集合；长度不足 2 时返回空集合。
    """
    chars = [ch for ch in text if not ch.isspace()]
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}


def check_grounding(answer: str, contexts: Sequence[str], *, threshold: float = 0.45) -> GroundingReport:
    """检查回答是否被参考资料支持。

    逐句计算「句中二元组在资料二元组集合中的占比」，低于 threshold 记为未支持；
    未支持句占比达到 1/3 时才给出提示，避免个别措辞差异造成误报。

    Args:
        answer: 待检查的回答正文。
        contexts: 参考资料原文列表。
        threshold: 单句覆盖率阈值，默认 0.45。

    Returns:
        含覆盖率、未支持句子与提示话术的报告。

    Raises:
        无。资料为空或回答为空时通过报告 note 表达，不抛异常。
    """
    context_bigrams: set[str] = set()
    for context in contexts:
        context_bigrams |= _bigrams(context)
    if not context_bigrams:
        return GroundingReport(covered_ratio=0.0, note="没有可用于核对的参考资料。")

    sentences = [s.strip() for s in _SENTENCE.findall(answer) if s.strip()]
    if not sentences:
        return GroundingReport(covered_ratio=0.0, note="回答内容为空，无法核对依据。")

    unsupported: list[str] = []
    total = 0.0
    for sentence in sentences:
        grams = _bigrams(sentence)
        if not grams:
            continue
        ratio = len(grams & context_bigrams) / len(grams)
        total += ratio
        if ratio < threshold:
            unsupported.append(sentence)

    covered = total / max(1, len(sentences))
    unsupported_ratio = len(unsupported) / max(1, len(sentences))
    # 仅少量句子未覆盖时不提示，避免正常改写被误判
    if not unsupported or unsupported_ratio < 0.34:
        return GroundingReport(covered_ratio=round(covered, 3), unsupported=unsupported)
    note = "回答中有部分内容未能在现有资料中直接核实，请谨慎参考。"
    return GroundingReport(
        covered_ratio=round(covered, 3),
        unsupported=unsupported,
        note=note,
    )
