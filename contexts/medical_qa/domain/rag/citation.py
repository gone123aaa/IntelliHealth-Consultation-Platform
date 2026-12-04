"""文献引用标注的解析与校验，以及文献标题的呈现清洗。

职责：
- 解析 LLM 输出中的 ``[n]`` / ``[n-m]`` 引用标注。
- 移除越界、[0]、跨度过大的无效标注，并记录被移除的内容。
- 统计有效引用编号，供上层决定附带多少条证据。
- 把抓取痕迹（`_NormalPdf`、``.pdf``）从文献标题里去掉，见 `document_title`。

主要定义：
- 常量：MAX_RANGE_SPAN 与三条正则。
- 数据类：CitationCheck。
- 函数：sanitize_citations（清洗）、cited_indices（收集编号）、document_title（标题清洗）。

统一约定：
- 只保留落在 ``1..limit`` 范围内的标注；
- 越界、``[0]``、跨度过大的区间视为无效，从正文中移除并记录，供上层提示用户；
- 供 evidence 决定需要附带多少条文献（引用到第几条，就至少给到第几条）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_RANGE_SPAN = 20
_CITATION = re.compile(r"\[(\d+)(?:\s*[-–—~～]\s*(\d+))?\]")
_EXTRA_SPACE = re.compile(r"[ \t]{2,}")
# 语料里有 23/26 篇的文件名带下载器后缀 `_NormalPdf`，`pdf_title()` 直接拿文件名当标题，
# 于是它出现在依据栏和兜底文案里，看着像乱码。清洗放在这里，所有出口共用。
_SCRAPE_SUFFIX = re.compile(r"[_\s]*normalpdf\b", re.IGNORECASE)
_DUP_MARK = re.compile(r"\s*\(\d+\)\s*$")
_PDF_EXT = re.compile(r"\.pdf$", re.IGNORECASE)


def document_title(title: str) -> str:
    """去掉文献标题里的抓取痕迹，保留可读标题。

    Args:
        title: 原始标题（通常是 PDF 文件名去扩展名）。

    Returns:
        清洗后的标题；清洗后为空时退回原值，不让依据栏出现空标题。
    """
    cleaned = _PDF_EXT.sub("", _SCRAPE_SUFFIX.sub("", title or ""))
    cleaned = _DUP_MARK.sub("", cleaned).strip(" _-·")
    return cleaned or (title or "").strip()


def _numbers(match: re.Match[str]) -> tuple[int, ...] | None:
    """把一条引用标注展开成编号元组。

    Args:
        match: 匹配到的引用正则对象。

    Returns:
        编号元组；区间倒置会自动纠正，跨度过大时返回 None。
    """
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else start
    if end < start:
        start, end = end, start
    if end - start > MAX_RANGE_SPAN:
        return None
    return tuple(range(start, end + 1))


def _valid(numbers: tuple[int, ...], limit: int) -> bool:
    """判断编号是否全部落在可用资料范围内。

    Args:
        numbers: 候选编号。
        limit: 本次可用资料条数。

    Returns:
        True 表示非空且所有编号都在 1..limit 内。
    """
    return bool(numbers) and all(1 <= number <= limit for number in numbers)


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """引用清洗结果。

    Attributes:
        text: 清洗后的正文。
        cited: 有效引用编号（升序、去重）。
        invalid: 被移除的原始标注文本。
    """

    text: str
    cited: tuple[int, ...]
    invalid: tuple[str, ...]

    @property
    def changed(self) -> bool:
        """判断正文是否因清洗而发生变化。

        Returns:
            True 表示至少移除了一处无效标注。
        """
        return bool(self.invalid)


def sanitize_citations(text: str, limit: int) -> CitationCheck:
    """移除无对应资料的引用标注；``limit`` 是本次可用资料条数。

    Args:
        text: LLM 生成正文。
        limit: 可用资料条数（有效编号上限）。

    Returns:
        清洗后的正文、有效编号与被移除的标注。
    """
    if not text:
        return CitationCheck("", (), ())

    pieces: list[str] = []
    last = 0
    cited: set[int] = set()
    invalid: list[str] = []
    for match in _CITATION.finditer(text):
        numbers = _numbers(match)
        if numbers is not None and _valid(numbers, limit):
            cited.update(numbers)
            continue
        # 无效标注：记录并从正文中剔除
        invalid.append(match.group(0))
        pieces.append(text[last : match.start()])
        last = match.end()

    if not invalid:
        return CitationCheck(text, tuple(sorted(cited)), ())

    pieces.append(text[last:])
    cleaned = _EXTRA_SPACE.sub(" ", "".join(pieces)).strip()
    return CitationCheck(cleaned, tuple(sorted(cited)), tuple(invalid))


def cited_indices(text: str, limit: int) -> tuple[int, ...]:
    """回答中有效引用的编号（升序、去重）。

    Args:
        text: 回答正文。
        limit: 可用资料条数。

    Returns:
        有效编号元组；无引用或 limit 非正时返回空元组。
    """
    if not text or limit <= 0:
        return ()
    cited: set[int] = set()
    for match in _CITATION.finditer(text):
        numbers = _numbers(match)
        if numbers is not None and _valid(numbers, limit):
            cited.update(numbers)
    return tuple(sorted(cited))
