from __future__ import annotations

import pytest

from contexts.medical_qa.domain.rag.citation import cited_indices, sanitize_citations


def test_valid_citations_are_kept_and_collected():
    check = sanitize_citations("结论[1]，补充[3]，区间[2-4]。", 4)
    assert check.text == "结论[1]，补充[3]，区间[2-4]。"
    assert check.cited == (1, 2, 3, 4)
    assert check.invalid == ()
    assert check.changed is False


def test_out_of_range_citation_is_removed():
    check = sanitize_citations("有效[1]，越界[5]。", 2)
    assert "[5]" not in check.text
    assert "[1]" in check.text
    assert check.invalid == ("[5]",)
    assert check.changed is True


def test_zero_citation_is_removed_and_reverse_range_is_valid():
    check = sanitize_citations("零[0]，逆序[3-1]，正常[2]。", 3)
    assert "[0]" not in check.text
    # 区间方向写反但编号本身有效，按有效处理
    assert "逆序[3-1]" in check.text
    assert check.cited == (1, 2, 3)


def test_range_span_too_large_is_invalid():
    check = sanitize_citations("大段[1-30]。", 30)
    assert "[1-30]" not in check.text
    assert check.invalid == ("[1-30]",)


def test_no_documents_makes_every_citation_invalid():
    check = sanitize_citations("随便说说[1]。", 0)
    assert "[1]" not in check.text
    assert check.text == "随便说说。"


def test_empty_text_and_no_citation():
    empty = sanitize_citations("", 3)
    assert empty.text == "" and empty.cited == ()
    plain = sanitize_citations("没有引用。", 3)
    assert plain.text == "没有引用。" and plain.cited == ()


@pytest.mark.parametrize(
    "text,limit,expected",
    [
        ("[1] 和 [2]", 3, (1, 2)),
        ("[2]", 1, ()),
        ("[1-4]", 4, (1, 2, 3, 4)),
        ("[4-2]", 5, (2, 3, 4)),
        ("[0]", 5, ()),
        ("没有标注", 5, ()),
    ],
)
def test_cited_indices(text: str, limit: int, expected: tuple[int, ...]):
    assert cited_indices(text, limit) == expected
