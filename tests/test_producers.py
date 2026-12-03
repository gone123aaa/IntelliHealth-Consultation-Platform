from __future__ import annotations

from contexts.medical_qa.domain.graph.producers import (
    DrugNameIndex,
    parse_drug_detail,
    parse_drug_details,
)

DRUGS = [
    "穿心莲内酯片",
    "感冒灵颗粒",
    "环酯红霉素片",
    "人血白蛋白",
    "阿莫西林胶囊",
    "头孢氨苄甲氧苄啶胶囊",
    "脂肪乳注射液(C14～24)",
]


def parse(entry: str):
    return parse_drug_detail(entry, DrugNameIndex(DRUGS))


def test_prefix_brand_before_standard_name():
    record = parse("惠普森穿心莲内酯片(穿心莲内酯片)")
    assert record is not None
    assert (record.drug, record.producer) == ("穿心莲内酯片", "惠普森")


def test_ascii_brand_is_kept():
    record = parse("999感冒灵颗粒(感冒灵颗粒)")
    assert record is not None
    assert (record.drug, record.producer) == ("感冒灵颗粒", "999")


def test_brand_only_when_standard_name_differs():
    record = parse("达发新(环酯红霉素片)")
    assert record is not None
    assert (record.drug, record.producer) == ("环酯红霉素片", "达发新")


def test_balanced_parentheses_inside_producer():
    record = parse("绿十字(中国)生物制品人血(人血白蛋白)")
    assert record is not None
    assert (record.drug, record.producer) == ("人血白蛋白", "绿十字(中国)生物制品")


def test_nested_and_truncated_standard_name():
    record = parse("国瑞脂肪乳注射液(C14～(脂肪乳注射液(C14～24))")
    assert record is not None
    assert (record.drug, record.producer) == ("脂肪乳注射液(C14～24)", "国瑞")


def test_bare_drug_name_without_producer_is_skipped():
    assert parse("阿莫西林胶囊") is None


def test_producer_equal_to_drug_is_skipped():
    assert parse("感冒灵颗粒(感冒灵颗粒)") is None


def test_single_char_prefix_is_skipped():
    assert parse("晨(感冒灵颗粒)") is None


def test_noise_catalog_names_do_not_match():
    index = DrugNameIndex(["125Ala", "C14～24"])
    assert len(index) == 0
    assert parse_drug_detail("125Ala(125Ala)", index) is None


def test_aggregate_counts_and_dedup():
    result = parse_drug_details(
        [
            "惠普森穿心莲内酯片(穿心莲内酯片)",
            "白云山穿心莲内酯片(穿心莲内酯片)",
            "白云山穿心莲内酯片(穿心莲内酯片)",
            "999感冒灵颗粒(感冒灵颗粒)",
            "无厂商信息",
        ],
        DRUGS,
    )
    assert result.total_entries == 5
    assert result.matched_entries == 4
    assert result.skipped_entries == 1
    assert result.mapping["穿心莲内酯片"] == frozenset({"惠普森", "白云山"})
    assert result.pair_count == 3
    assert result.producer_count == 3
    assert result.drug_count == 2
