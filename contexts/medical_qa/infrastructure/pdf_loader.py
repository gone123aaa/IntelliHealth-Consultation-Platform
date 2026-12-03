"""PDF 文本抽取（pymupdf）。

职责：
- 扫描语料目录下的 PDF。
- 把单个 PDF 转成 (页码, 文本) 序列，供切块使用。

主要定义：
- 函数：list_pdfs / load_pdf / pdf_title。
"""

from __future__ import annotations

import logging
from pathlib import Path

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


def load_pdf(path: Path) -> list[tuple[int, str]]:
    """逐页抽取 PDF 文本。

    Args:
        path: PDF 文件路径。

    Returns:
        (页码, 文本) 列表，跳过空页；文件打不开时返回空列表。
    """
    import pymupdf

    pages: list[tuple[int, str]] = []
    try:
        document = pymupdf.open(str(path))
    except Exception as exc:
        logger.warning("open pdf failed: %s (%s)", path.name, exc)
        return pages
    try:
        for page_no, page in enumerate(document, start=1):
            try:
                text = page.get_text("text") or ""
            except Exception:
                text = ""
            if text.strip():
                pages.append((page_no, text))
    finally:
        document.close()
    return pages


def pdf_title(path: Path) -> str:
    """用文件名（去扩展名）作为文档标题。

    Args:
        path: PDF 文件路径。

    Returns:
        文件名词干。
    """
    return path.stem
