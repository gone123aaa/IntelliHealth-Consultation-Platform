"""入库前的版面清理：乱码页、页眉页脚、参考文献、断行。

职责：
- 在切块之前，把「PDF 里有、但不该进索引」的东西去掉。
- 每条规则都可单独关闭、都返回计数，便于对比清洗前后的索引质量。

主要定义：
- 数据类：Block / Page / CleanStats。
- 函数：suspicious_ratio（乱码判定）、repeated_lines（跨页重复行）、
  clean_document（整篇清理）。

设计取舍（2026-12-04，依据 var/pdf_columns 的实测）：
- **不做双栏重排**。95/205 页是双栏，但 PyMuPDF 默认按内容流输出，本语料的内容流
  本身就是「先左栏、后右栏」，实测交错块为 0。真正制造交错的是 `sort=True`
  （按 y 排序会把两栏同一视觉行并成一行），所以宁可什么都不做，也不能开那个开关。
- 乱码页的阈值不写死：先用 var/clean_dryrun.py 量 205 页的可疑字符分布，
  取「7 页乱码」与其余页之间的空隙。常量只是兜底默认值。
- 页眉页脚靠**跨页重复**识别，而不是「前 N 行」：本语料的页眉有时在块内，
  有时单独成块，按位置切会误伤正文。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# 整页汉字占比低于它，且页内字数够多，判为抽取失败（实测：坏页 0.000，正常页最低 0.003）
GARBLED_CJK_SHARE = 0.002
GARBLED_MIN_CHARS = 200
# 一行出现在「至少这么多页」且「至少这么多比例」的页面上，判为页眉页脚
HEAD_MIN_PAGES = 3
HEAD_SHARE = 0.3
# 块内超过一半的行都是页眉页脚时，整块丢弃（标题页的刊头常与正文同块）
HEAD_BLOCK_SHARE = 0.5
# 页眉页脚只可能出现在页面上下这个比例内（逐行删除时用）
HEAD_BAND = 0.2
# 参考文献标记只在这个位置之后才当作「文末参考文献」，避免误切正文里的引用章节
REF_TAIL_SHARE = 0.5

_REF_HEADING = re.compile(r"^\s*(参\s*考\s*文\s*献|references?|bibliography)\s*[:：]?", re.IGNORECASE)
# 英文行尾连字符 + 下一行小写字母：断词，合并
_HYPHEN_BREAK = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_DIGITS = re.compile(r"[0-9０-９]+")
_SPACES = re.compile(r"\s+")
_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

# 常见字符区间：CJK 统一汉字、ASCII 可打印、全角标点与字母数字、常用符号
_ALLOWED_RANGES = (
    (0x0020, 0x007E),  # ASCII
    (0x00B7, 0x00B7),  # ·
    (0x2010, 0x2027),  # 破折号、引号、省略号
    (0x3000, 0x303F),  # CJK 标点
    (0x4E00, 0x9FFF),  # 汉字
    (0x3400, 0x4DBF),  # 扩展 A
    (0xFF00, 0xFFEF),  # 全角
)


@dataclass(frozen=True, slots=True)
class Block:
    """PDF 里的一个文本块。

    Attributes:
        text: 块内文本（保留换行）。
        x0: 左边界。
        y0: 上边界。
        x1: 右边界。
        y1: 下边界。
    """

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class Page:
    """一页的文本块与尺寸。

    Attributes:
        number: 页码，从 1 开始。
        width: 页面宽度（pt）。
        height: 页面高度（pt）。
        blocks: 文本块，按内容流顺序。
    """

    number: int
    width: float
    height: float
    blocks: tuple[Block, ...]


@dataclass(frozen=True, slots=True)
class CleanStats:
    """一次清理的统计，写进 manifest 便于前后对比。

    Attributes:
        dropped_pages: 被判为乱码而丢掉的页码。
        dropped_lines: 被当成页眉页脚删掉的行数。
        dropped_ref_blocks: 被当成参考文献删掉的块数。
        merged_hyphens: 合并掉的断行连字符数量。
    """

    dropped_pages: tuple[int, ...] = ()
    dropped_lines: int = 0
    dropped_ref_blocks: int = 0
    merged_hyphens: int = 0

    def add(self, other: "CleanStats") -> "CleanStats":
        """合并另一次清理的统计。

        Args:
            other: 另一篇文档的统计。

        Returns:
            逐项相加的新统计（页码不合并，只保留本页序号）。
        """
        return CleanStats(
            dropped_pages=self.dropped_pages,
            dropped_lines=self.dropped_lines + other.dropped_lines,
            dropped_ref_blocks=self.dropped_ref_blocks + other.dropped_ref_blocks,
            merged_hyphens=self.merged_hyphens + other.merged_hyphens,
        )


def _allowed(char: str) -> bool:
    """判断字符是否属于「正常文本」的字符集。

    Args:
        char: 单个字符。

    Returns:
        True 表示在白名单区间内。
    """
    code = ord(char)
    return any(low <= code <= high for low, high in _ALLOWED_RANGES)


def suspicious_ratio(text: str) -> float:
    """计算一段文本里「可疑字符」的占比。

    可疑字符指不在常用汉字/ASCII/全角/常用标点区间内的字符——字形编码损坏的
    PDF 抽出来通常就是这类字符（私有区、替换符、拉丁扩展乱码）。

    Args:
        text: 待检查的文本。

    Returns:
        可疑字符数 / 非空白字符数；空文本返回 0。
    """
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    bad = sum(1 for char in chars if not _allowed(char))
    return bad / len(chars)


def cjk_share(text: str) -> float:
    """计算汉字在非空白字符里的占比。

    Args:
        text: 待检查的文本。

    Returns:
        汉字数 / 非空白字符数；空文本返回 0。
    """
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    return len(_CJK.findall(text)) / len(chars)


def looks_garbled(
    page: Page,
    *,
    min_share: float = GARBLED_CJK_SHARE,
    min_chars: int = GARBLED_MIN_CHARS,
) -> bool:
    """判断整页是否为抽取失败（文字不可用）。

    判据是「整页几乎没有汉字」：这是中文语料，正常页的汉字占比都在 3% 以上，
    而字形编码损坏的页抽出来全是拉丁字母与符号（实测某一篇 5 页全是 0.000）。
    这比「可疑字符占比」稳，因为「标点被映射成 `!"#`」的页汉字照样可读，
    不该整页丢弃——那种页只损失标点，不属于抽取失败。

    Args:
        page: 待判断的页。
        min_share: 汉字占比阈值。
        min_chars: 少于这么多字符的页不判（避免把封面、图页误杀）。

    Returns:
        True 表示这页的文字不可用。
    """
    text = "".join(block.text for block in page.blocks)
    chars = sum(1 for char in text if not char.isspace())
    if chars < min_chars:
        return False
    return cjk_share(text) < min_share


def _normalize_line(line: str) -> str:
    """把一行归一化成「去数字、去空白」的键，用于跨页比对。

    Args:
        line: 原始行。

    Returns:
        归一化后的键；空行返回空串。
    """
    return _SPACES.sub("", _DIGITS.sub("", line)).strip()


def repeated_lines(pages: Sequence[Page], *, min_pages: int = HEAD_MIN_PAGES, share: float = HEAD_SHARE) -> frozenset[str]:
    """找出跨页重复出现的行，作为页眉页脚候选。

    Args:
        pages: 同一篇文档的全部页。
        min_pages: 至少出现在这么多页上才算。
        share: 同时要求出现在这么多比例的页面上。

    Returns:
        归一化后的行文本集合。
    """
    if len(pages) < min_pages:
        return frozenset()
    need = max(min_pages, int(len(pages) * share))
    counter: dict[str, int] = {}
    for page in pages:
        seen: set[str] = set()
        for block in page.blocks:
            # 只统计页面上下边缘的块：正文段落即使跨页重复（如表格行），也不该被当成页眉
            in_band = block.y0 <= page.height * HEAD_BAND or block.y1 >= page.height * (1 - HEAD_BAND)
            if not in_band:
                continue
            for line in block.text.splitlines():
                key = _normalize_line(line)
                # 太短的行（页码、单字）不做页眉判定，交给长度规则
                if len(key) < 4 or key in seen:
                    continue
                seen.add(key)
                counter[key] = counter.get(key, 0) + 1
    return frozenset(key for key, count in counter.items() if count >= need)


def drop_running_heads(pages: Sequence[Page], repeated: frozenset[str], *, band: float = HEAD_BAND) -> tuple[list[Page], int]:
    """删掉页面上下边缘的重复行。

    Args:
        pages: 页列表。
        repeated: 重复行集合。
        band: 只处理页面上下这个比例内的块。

    Returns:
        (处理后页列表, 删除行数)。
    """
    if not repeated:
        return list(pages), 0
    kept_pages: list[Page] = []
    dropped = 0
    for page in pages:
        kept_blocks: list[Block] = []
        for block in page.blocks:
            lines = [line for line in block.text.splitlines() if line.strip()]
            heads = sum(1 for line in lines if _normalize_line(line) in repeated)
            # 块内过半都是页眉页脚：整块丢掉（标题页的刊头常与正文挤在同一块里，
            # 逐行删会留下「第47卷 第3期 2026年5月 Vol.47 No.3」这种残渣）
            if lines and heads / len(lines) >= HEAD_BLOCK_SHARE:
                dropped += heads
                continue
            in_band = block.y0 <= page.height * band or block.y1 >= page.height * (1 - band)
            if not in_band or not heads:
                kept_blocks.append(block)
                continue
            kept = [line for line in lines if _normalize_line(line) not in repeated]
            dropped += len(lines) - len(kept)
            text = "\n".join(kept).strip()
            if text:
                kept_blocks.append(
                    Block(text=text, x0=block.x0, y0=block.y0, x1=block.x1, y1=block.y1)
                )
        kept_pages.append(Page(page.number, page.width, page.height, tuple(kept_blocks)))
    return kept_pages, dropped


def cut_references(pages: Sequence[Page], *, tail_share: float = REF_TAIL_SHARE) -> tuple[list[Page], int]:
    """从参考文献标题处整段剥离。

    只在标记出现在全文后 25% 的块序列里才切：正文里也会有「参考文献」小节标题，
    但它们通常在前半部分，切了会误删。

    Args:
        pages: 页列表。
        tail_share: 判定为「文末」的位置比例。

    Returns:
        (处理后页列表, 删除块数)。
    """
    flat = [(page_index, block_index) for page_index, page in enumerate(pages) for block_index in range(len(page.blocks))]
    if not flat:
        return list(pages), 0
    start_at = int(len(flat) * (1 - tail_share))
    cut_from: tuple[int, int] | None = None
    for position in range(start_at, len(flat)):
        page_index, block_index = flat[position]
        text = pages[page_index].blocks[block_index].text.strip()
        if _REF_HEADING.match(text.splitlines()[0] if text else ""):
            cut_from = (page_index, block_index)
            break
    if cut_from is None:
        return list(pages), 0

    kept: list[Page] = []
    removed = 0
    for page_index, page in enumerate(pages):
        if page_index < cut_from[0]:
            kept.append(page)
            continue
        limit = cut_from[1] if page_index == cut_from[0] else 0
        kept_blocks = list(page.blocks[:limit])
        removed += len(page.blocks) - len(kept_blocks)
        if kept_blocks:
            kept.append(Page(page.number, page.width, page.height, tuple(kept_blocks)))
    return kept, removed


def merge_hyphenation(text: str) -> tuple[str, int]:
    """合并英文断行连字符（`hyper-\\ntension` → `hypertension`）。

    Args:
        text: 页面文本。

    Returns:
        (合并后的文本, 合并次数)。
    """
    merged, count = _HYPHEN_BREAK.subn(r"\1\2", text)
    return merged, count


def page_text(page: Page) -> str:
    """把一页的块拼成文本（保持内容流顺序）。

    Args:
        page: 页对象。

    Returns:
        页文本。
    """
    return "\n".join(block.text for block in page.blocks if block.text.strip())


def clean_document(
    pages: Sequence[Page],
) -> tuple[list[tuple[int, str]], CleanStats]:
    """对整篇文档做清理，返回可直接切块的 (页码, 文本) 序列。

    Args:
        pages: 同一篇文档的全部页。

    Returns:
        (清理后的页文本列表, 统计)。
    """
    kept: list[Page] = []
    dropped_pages: list[int] = []
    for page in pages:
        if looks_garbled(page):
            dropped_pages.append(page.number)
        else:
            kept.append(page)

    repeated = repeated_lines(kept)
    kept, dropped_lines = drop_running_heads(kept, repeated)
    kept, dropped_ref_blocks = cut_references(kept)

    merged_hyphens = 0
    texts: list[tuple[int, str]] = []
    for page in kept:
        text, count = merge_hyphenation(page_text(page))
        merged_hyphens += count
        if text.strip():
            texts.append((page.number, text))

    return texts, CleanStats(
        dropped_pages=tuple(dropped_pages),
        dropped_lines=dropped_lines,
        dropped_ref_blocks=dropped_ref_blocks,
        merged_hyphens=merged_hyphens,
    )
