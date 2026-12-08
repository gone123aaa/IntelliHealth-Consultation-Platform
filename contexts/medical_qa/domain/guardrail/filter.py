"""按句剔除无法核实的陈述。

职责：
- 事实护栏给出 `unsupported`（模型判定的无依据原句）后，只删掉这些句子，
  保留同一段答案里其余能核实的部分，而不是把整段答案一起丢掉。
- 删不干净就不删：只要有一句无依据陈述对不上句子、或者删完不剩实质内容，
  调用方应当退回原来的整段拦截，避免漏出未经核实的内容。
- 护栏拦下却没有给出可定位的原句（`unsupported` 为空，或全是标点/引用/空白）
  时同样返回不可用：没有句子可删，不等于答案可信，不能让原答案绕过去。

主要定义：
- 常量：FILTERED_NOTE。
- 数据类：FilterResult。
- 函数：filter_unsupported、note_for。

为什么按句而不是整段：
R01/R12 这类实跑里，护栏只指出 1~2 处具体事实，整段换成「已不予展示」会连
可核实的结论、文献证据一起丢掉，用户拿不到任何能用的信息。按句删除是护栏
结论的自然粒度：它列举的就是「原句」。

为什么匹配不上要整段拦：
模型的复述可能改写句子，删不掉的陈述仍有留在正文里的风险。这里宁可保守，
也不把「没删干净」的答案当成已核实答案展示。
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# 一句话的切分点：中文/英文句末标点与分号；换行单独保留，不并进句子。
# 句末紧跟的 [n] 引用标记要跟着这一句走，否则删句时会把上一句的出处一起删掉。
_SENTENCE = re.compile(
    r"[^。！？!?；;\n]+(?:[。！？!?；;](?:\s*\[\d+\])*|(?=\n|$))"
)
_CITATION = re.compile(r"\[\d+\]")
# 项目符号 / 编号独占一行时，删掉句子后会剩下一行「- 」「1.」，一并清理
_ORPHAN_MARK = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.、)])\s*$")
_MANY_BLANKS = re.compile(r"\n{3,}")
_WORDLIKE = re.compile(r"\w+")

FILTERED_NOTE = "已隐藏 {count} 处无法在资料中核实的内容。"

# 删完至少还要留下这么多「有效字符」才算可用；只剩标点/项目符号时退回整段拦截
MIN_KEPT_CHARS = 12

# 改写过的复述用相似度兜底；太短的句子只认包含关系，避免误删
SIMILARITY = 0.85
MIN_SIMILARITY_CHARS = 6


@dataclass(frozen=True, slots=True)
class FilterResult:
    """按句过滤的结果。

    Attributes:
        text: 过滤后的正文；没有可保留内容时为空串。
        removed: 删掉的句子数。
        unmatched: 没能落到任何一句上的无依据陈述；非空时结果不可用。
    """

    text: str
    removed: int
    unmatched: tuple[str, ...]

    @property
    def usable(self) -> bool:
        """是否可以作为部分答案展示。

        Returns:
            所有无依据陈述都删掉了，且剩余正文有实质内容时为 True。
        """
        return bool(self.text) and not self.unmatched


def _norm(text: str) -> str:
    """归一化用于比较的文本：去引用编号、标点、空白与大小写差异。

    Args:
        text: 原句或断言。

    Returns:
        只保留文字与数字的归一化串。
    """
    plain = _CITATION.sub("", str(text or ""))
    return "".join(_WORDLIKE.findall(plain)).lower()


def _matches(sentence: str, claim: str) -> bool:
    """判断一句正文是否就是护栏指出的那句。

    Args:
        sentence: 归一化后的正文句子。
        claim: 归一化后的无依据陈述。

    Returns:
        是否为同一句。
    """
    if not sentence or not claim:
        return False
    if claim in sentence:
        return True
    # 模型有时把相邻两句合成一条，或反过来只摘了半句
    if len(sentence) >= MIN_SIMILARITY_CHARS and sentence in claim:
        return True
    if min(len(sentence), len(claim)) < MIN_SIMILARITY_CHARS:
        return False
    return difflib.SequenceMatcher(None, sentence, claim).ratio() >= SIMILARITY


def _clean(text: str) -> str:
    """清理删句后留下的空项目符号与多余空行。

    Args:
        text: 删句后的正文。

    Returns:
        清理后的正文。
    """
    text = _ORPHAN_MARK.sub("", text)
    text = _MANY_BLANKS.sub("\n\n", text)
    return text.strip()


def filter_unsupported(text: str, claims: tuple[str, ...] | list[str]) -> FilterResult:
    """按句删掉护栏指出的无依据陈述。

    Args:
        text: 模型生成的正文（已清洗引用）。
        claims: 护栏返回的 `unsupported` 原句列表。

    Returns:
        过滤结果；`usable` 为假（断言对不上、剩余太短、或没有可定位断言）时，
        调用方应退回整段拦截。
    """
    raw_claims = [str(item or "") for item in claims]
    indexed = [(index, _norm(claim)) for index, claim in enumerate(raw_claims)]
    indexed = [(index, norm) for index, norm in indexed if norm]
    if not indexed:
        # 调用方只在护栏判了「没过」时才进来：没有可定位的原句就无从按句删
        # （典型是模型只给 grounded=false、没列句子），只能整段放弃；照原样
        # 返回正文等于把护栏拦下的答案又放了出去。
        return FilterResult(
            text="",
            removed=0,
            unmatched=tuple(claim for claim in raw_claims if claim),
        )

    spans: list[tuple[int, int]] = []
    matched: set[int] = set()
    for match in _SENTENCE.finditer(text):
        raw = match.group(0)
        sentence = _norm(raw)
        if not sentence:
            continue
        # 一条断言可能跨多句（护栏偶尔会把相邻两句合成一条）：每一句都要比对，
        # 不能因为这条断言已经匹配过第一句就跳过后面的句子。
        hit = False
        for index, claim in indexed:
            if _matches(sentence, claim):
                matched.add(index)
                hit = True
        if hit:
            spans.append((match.start(), match.end()))

    if not spans:
        unmatched = tuple(raw_claims[index] for index, _ in indexed)
        return FilterResult(text=_clean(text), removed=0, unmatched=unmatched)

    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    kept = _clean("".join(pieces))

    unmatched = tuple(
        raw_claims[index] for index, _ in indexed if index not in matched
    )
    if len(_norm(kept)) < MIN_KEPT_CHARS:
        # 删完不剩东西：调用方应整段拦截，而不是展示一条只剩标点的答案
        return FilterResult(text="", removed=len(spans), unmatched=unmatched)
    return FilterResult(text=kept, removed=len(spans), unmatched=unmatched)


def note_for(count: int) -> str:
    """生成给用户看的部分隐藏说明。

    Args:
        count: 被删除的句子数。

    Returns:
        说明文案。
    """
    return FILTERED_NOTE.format(count=count)
