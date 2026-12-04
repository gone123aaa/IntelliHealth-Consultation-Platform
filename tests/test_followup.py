"""多轮翻页请求：识别说法、推导偏移、夹住上限。"""

from __future__ import annotations

from contexts.medical_qa.application.followup import MAX_PAGE, PageRequest, parse_page_request
from contexts.medical_qa.domain.graph.validator import page

PREV = (
    "MATCH (d:Disease)-[:has_symptom]->(s:Symptom) WHERE s.name = $name "
    "RETURN DISTINCT d.name AS name LIMIT 30"
)


def test_strong_page_request_with_number():
    # 线上原话：上一页是 LIMIT 30，所以这一页从第 31 条开始
    assert parse_page_request("再列出30种", PREV) == PageRequest(offset=30, limit=30)


def test_page_request_without_number_reuses_previous_limit():
    assert parse_page_request("还有吗", PREV) == PageRequest(offset=30, limit=30)


def test_display_wording_counts_as_paging():
    # 线上原话「再显示5种药」：2026-12-04 之前不在词表里，被当成新问题，
    # 生成式查询把 5 当成 LIMIT，只取 5 条还答「无法再列」
    assert parse_page_request("再显示5种药", PREV) == PageRequest(offset=30, limit=5)
    assert parse_page_request("显示10个", PREV) == PageRequest(offset=30, limit=10)


def test_second_page_continues_from_skip():
    first = page(PREV, 30, 30)
    assert parse_page_request("再列30个", first) == PageRequest(offset=60, limit=30)


def test_limit_is_capped():
    assert parse_page_request("再列500个", PREV).limit == MAX_PAGE


def test_no_previous_cypher_means_no_paging():
    assert parse_page_request("再列出30种", None) is None


def test_entity_follow_up_is_not_paging():
    # 「还有点头晕呢」是换了个问题，不是翻页（线上真实出现过这句）
    assert parse_page_request("还有点头晕呢", PREV) is None


def test_long_question_is_not_paging():
    assert (
        parse_page_request("再列出30种腹痛相关的疾病，并说明每种疾病的常见诱因和注意事项", PREV)
        is None
    )
