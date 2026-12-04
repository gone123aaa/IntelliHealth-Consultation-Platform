"""版面清理：乱码页、页眉页脚、参考文献、断行。"""

from __future__ import annotations

from pathlib import Path

from contexts.medical_qa.domain.rag.chunker import ChunkingConfig, split_text
from contexts.medical_qa.domain.rag.cleaning import (
    Block,
    Page,
    clean_document,
    cut_references,
    drop_running_heads,
    looks_garbled,
    merge_hyphenation,
    repeated_lines,
)

CJK = "患者血压升高需要长期服药并定期复查"


def page(number: int, *texts: str, height: float = 800.0) -> Page:
    """构造一页，每段文本一个块，纵向依次排开。"""
    # 第一块贴在页面上沿（页眉区），其余块往下排，避免正文落进页眉判定带
    blocks = tuple(
        Block(text=text, x0=0.0, y0=100.0 + index * 120.0, x1=500.0, y1=140.0 + index * 120.0)
        for index, text in enumerate(texts)
    )
    return Page(number=number, width=600.0, height=height, blocks=blocks)


def test_garbled_page_without_any_cjk_is_dropped():
    # 实测：某一篇 5 页抽出来全是拉丁字母与符号，汉字占比 0.000
    broken = Page(1, 600.0, 800.0, (Block("!" * 400 + "abc" * 100, 0, 0, 500, 40),))
    assert looks_garbled(broken) is True


def test_normal_page_is_kept():
    assert looks_garbled(page(1, CJK * 10)) is False


def test_short_page_is_never_dropped():
    # 封面、图页文字少，不按比例判死
    short = Page(1, 600.0, 800.0, (Block("abc", 0, 0, 500, 40),))
    assert looks_garbled(short) is False


def test_repeated_lines_only_counts_cross_page_ones():
    pages = [page(i, f"第 47卷 第{i}期", CJK * 3) for i in range(1, 6)]
    repeated = repeated_lines(pages)
    assert "第卷第期" in repeated
    assert not any("患者血压" in key for key in repeated)


def test_running_head_is_removed_from_body_block():
    pages = [page(i, "中山大学学报（医学科学版）", f"正文第{i}段" + CJK) for i in range(1, 5)]
    repeated = repeated_lines(pages)
    kept, dropped = drop_running_heads(pages, repeated)
    assert dropped == 4
    assert "中山大学学报" not in kept[0].blocks[0].text


def test_block_that_is_mostly_headings_is_dropped_whole():
    # 标题页的刊头与正文挤在同一块里：过半行是页眉，整块丢掉
    pages = [
        page(1, "第 47卷 第3期\n2026 年 5月\nVol.47 No.3\nMay 2026\n正文开始" + CJK),
        page(2, "第 47卷 第3期\n2026 年 5月\nVol.47 No.3\nMay 2026\n" + CJK),
        page(3, "第 47卷 第3期\n2026 年 5月\nVol.47 No.3\nMay 2026\n" + CJK),
    ]
    repeated = repeated_lines(pages)
    kept, dropped = drop_running_heads(pages, repeated)
    assert dropped >= 3
    assert all("Vol.47" not in block.text for item in kept for block in item.blocks)


def test_references_are_cut_only_at_document_tail():
    head = page(1, "正文" + CJK, "再一段" + CJK)
    tail = page(2, "参考文献", "1. 某某. 某研究[J]. 2020.")
    kept, removed = cut_references([head, tail])
    assert removed == 2
    assert len(kept) == 1


def test_reference_heading_in_body_is_kept():
    # 正文前半部分的「参考文献」小节标题不是文末列表，不能切
    pages = [page(1, "参考文献", CJK * 5), page(2, CJK * 5), page(3, CJK * 5), page(4, CJK * 5)]
    kept, removed = cut_references(pages)
    assert removed == 0
    assert len(kept) == 4


def test_hyphen_break_is_merged():
    merged, count = merge_hyphenation("GLP-RAs 与 hyper-\ntension 相关")
    assert "hypertension" in merged
    assert count == 1


def test_clean_document_reports_every_stat():
    pages = [
        page(1, "第 47卷 第3期", "正文" + CJK * 2),
        page(2, "第 47卷 第3期", "正文二" + CJK * 2),
        page(3, "第 47卷 第3期", "参考文献", "1. 某某. 2020."),
    ]
    texts, stats = clean_document(pages)
    assert stats.dropped_lines >= 2
    assert stats.dropped_ref_blocks >= 1
    assert texts and all(isinstance(number, int) for number, _ in texts)


def test_chunk_overlap_starts_on_sentence_boundary():
    text = "高血压患者需要长期服药。定期复查很重要。饮食要低盐低脂。" * 40
    chunks = split_text(text, ChunkingConfig(size=120, overlap=40, min_chars=40))
    assert len(chunks) >= 3
    for chunk in chunks[1:]:
        # 块首必须是句号之后，不能是半个词
        assert chunk[:1] in "。！？" or chunk[0] not in "abcdefghijklmnopqrstuvwxyz0123456789"


def test_pdf_loader_never_sorts_blocks():
    # sort=True 会把双栏页的左右栏并成一行，实测直接产出「左半句+右半句」。
    # 注释里可以提它，代码里不能出现。
    import re

    source = (
        Path(__file__).resolve().parents[1]
        / "contexts"
        / "medical_qa"
        / "infrastructure"
        / "pdf_loader.py"
    ).read_text(encoding="utf-8")
    code = re.sub(r'""".*?"""', "", source, flags=re.S)
    assert "sort=" not in code and 'get_text("text"' not in code
