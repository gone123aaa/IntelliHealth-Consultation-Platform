from __future__ import annotations

from contexts.medical_qa.application.addition import parse_addition


def test_addition_combines_with_previous_question():
    request = parse_addition("再加上发烧", "腹痛都可能是什么病")
    assert request is not None
    assert request.term == "发烧"
    assert request.question == "腹痛都可能是什么病，同时也要有发烧"


def test_addition_accepts_common_phrasings():
    for text in ("+发烧", "再加发烧呢", "同时有发烧", "还要有发烧吗", "还有发烧？"):
        request = parse_addition(text.replace("+", "加上"), "腹痛都可能是什么病")
        assert request is not None, text
        assert request.term == "发烧"


def test_addition_needs_a_previous_question():
    # 没有上文就是普通问题，别把它当成叠加
    assert parse_addition("再加上发烧", None) is None
    assert parse_addition("再加上发烧", "  ") is None


def test_paging_is_not_addition():
    assert parse_addition("再列出30种", "哪些病的症状是腹痛") is None


def test_long_sentence_is_not_addition():
    long_text = "再" + "加上" + "很" * 30
    assert parse_addition(long_text, "腹痛都可能是什么病") is None


def test_addition_strips_trailing_question_mark():
    request = parse_addition("再加上发烧呢？", "哪些病的症状是腹痛")
    assert request is not None
    assert request.question == "哪些病的症状是腹痛，同时也要有发烧"


def test_second_addition_accumulates():
    first = parse_addition("再加上发烧", "腹痛都可能是什么病")
    assert first is not None
    second = parse_addition("再加头痛", first.question)
    assert second is not None
    assert second.question == "腹痛都可能是什么病，同时也要有发烧，同时也要有头痛"
