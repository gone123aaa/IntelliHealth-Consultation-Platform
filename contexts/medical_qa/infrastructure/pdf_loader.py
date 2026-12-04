"""PDF 文本抽取（pymupdf）。

职责：
- 扫描语料目录下的 PDF。
- 把单个 PDF 转成带版面的文本块（`Page` / `Block`），供清洗与切块使用。

主要定义：
- 函数：list_pdfs / load_pdf_blocks / load_pdf / pdf_title。

设计取舍（2026-12-04）：
- **不使用 `sort=True`**。它按 y 坐标重排，会把双栏页的左右栏同一视觉行并成一行，
  实测直接产出「左半句 + 右半句」的块。本语料的内容流本身就是按栏写入的，
  默认顺序已经是「先左栏、后右栏」，不需要任何重排（见 domain/rag/cleaning.py）。
- 抽块只拿原文，不做任何删改；清洗在 `domain/rag/cleaning.py` 里，可单测。
"""

from __future__ import annotations

import logging
from pathlib import Path

from contexts.medical_qa.domain.rag.cleaning import Block, Page, page_text

logger = logging.getLogger(__name__)


def list_pdfs(directory: Path) -> list[Path]:
    """递归列出目录下的全部 PDF 文件。

    Args:
        directory: 语料目录。

    Returns:
        按路径排序的 PDF 文件列表；目录不存在时返回空列表。
    """
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*.pdf") if p.is_file())


def load_pdf_blocks(path: Path) -> list[Page]:
    """逐页抽取带 bbox 的文本块。

    Args:
        path: PDF 文件路径。

    Returns:
        页列表，跳过没有文字的页；文件打不开时返回空列表。
    """
    import pymupdf

    pages: list[Page] = []
    try:
        document = pymupdf.open(str(path))
    except Exception as exc:
        logger.warning("open pdf failed: %s (%s)", path.name, exc)
        return pages
    try:
        for page_no, page in enumerate(document, start=1):
            try:
                raw = page.get_text("blocks") or []
            except Exception:
                raw = []
            blocks = tuple(
                Block(text=str(item[4]), x0=float(item[0]), y0=float(item[1]), x1=float(item[2]), y1=float(item[3]))
                for item in raw
                if len(item) >= 5 and str(item[4]).strip()
            )
            if not blocks:
                continue
            rect = page.rect
            pages.append(Page(number=page_no, width=float(rect.width), height=float(rect.height), blocks=blocks))
    finally:
        document.close()
    return pages


def load_pdf(path: Path) -> list[tuple[int, str]]:
    """逐页抽取纯文本（不做清洗，保持旧接口）。

    Args:
        path: PDF 文件路径。

    Returns:
        (页码, 文本) 列表，跳过空页；文件打不开时返回空列表。
    """
    return [
        (page.number, page_text(page))
        for page in load_pdf_blocks(path)
        if page_text(page).strip()
    ]


def pdf_title(path: Path) -> str:
    """用文件名（去扩展名）作为文档标题。

    Args:
        path: PDF 文件路径。

    Returns:
        文件名词干。
    """
    return path.stem
