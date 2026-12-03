"""异构融合的纯函数：检索词抽取、query 扩展、提示词分区。"""

from __future__ import annotations

from contexts.medical_qa.domain.strategy.fusion import (
    MAX_TERMS,
    build_followup_query,
    build_fusion_prompt,
    entity_terms,
)


def test_entity_terms_picks_titles_and_list_items():
    terms = entity_terms("高血压的常用药物包括：硝苯地平、氨氯地平。", ["高血压"])
    assert terms[0] == "高血压"
    assert "硝苯地平" in terms
    assert "氨氯地平" in terms


def test_entity_terms_handles_nl2cypher_format():
    terms = entity_terms("根据知识图谱：头痛、头晕。", [])
    assert terms == ("头痛", "头晕")


def test_entity_terms_dedupes():
    terms = entity_terms("根据知识图谱：头痛、头痛、头晕。", ["头痛"])
    assert terms == ("头痛", "头晕")


def test_entity_terms_drops_long_tokens():
    long_token = "这是一个非常非常长的短语不应该作为检索词"
    terms = entity_terms(f"根据知识图谱：{long_token}、头痛。", [])
    assert terms == ("头痛",)


def test_entity_terms_respects_limit():
    text = "根据知识图谱：" + "、".join(f"词{i}" for i in range(30)) + "。"
    assert len(entity_terms(text, [])) == MAX_TERMS


def test_entity_terms_empty_input():
    assert entity_terms("", []) == ()


def test_followup_query_keeps_question_and_appends_terms():
    query = build_followup_query("高血压吃什么药", ["高血压", "硝苯地平"])
    assert query.startswith("高血压吃什么药")
    assert "硝苯地平" in query


def test_followup_query_skips_terms_already_in_question():
    query = build_followup_query("高血压有什么症状", ["高血压"])
    assert query == "高血压有什么症状"


def test_followup_query_without_terms_returns_question():
    assert build_followup_query("高血压", []) == "高血压"


def test_fusion_prompt_puts_facts_before_documents():
    prompt = build_fusion_prompt("问题", "事实", ["[1] 文献"])
    assert prompt.index("【图谱事实】") < prompt.index("【文献摘录】") < prompt.index("【问题】")


def test_fusion_prompt_marks_empty_sections():
    prompt = build_fusion_prompt("问题", "", [])
    assert "（无）" in prompt
