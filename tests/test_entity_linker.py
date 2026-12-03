from __future__ import annotations

from contexts.medical_qa.domain.model import EntityLabel
from tests.fake_ports import ALIASES, CATALOG, make_linker


def names(text: str) -> list[tuple[str, str]]:
    return [(e.name, e.label.value) for e in make_linker().link(text)]


def test_exact_disease():
    assert names("高血压有什么症状") == [("高血压", "Disease")]


def test_longest_match_wins_over_prefix():
    # 感冒灵颗粒 是药品，不能被拆成 感冒
    assert names("感冒灵颗粒能治什么病") == [("感冒灵颗粒", "Drug")]


def test_same_word_in_two_labels_returns_both():
    result = names("咳嗽怎么办")
    assert ("咳嗽", "Disease") in result
    assert ("咳嗽", "Symptom") in result


def test_multiple_entities_ordered_by_position():
    result = names("我有高血压和糖尿病")
    assert result == [("高血压", "Disease"), ("糖尿病", "Disease")]


def test_alias_mapping():
    entity = make_linker().link("我血压高怎么办")[0]
    assert entity.name == "高血压"
    assert entity.match == "alias"


def test_no_entity():
    assert names("最近总觉得不舒服") == []
    assert make_linker().link("") == []


def test_single_char_names_are_ignored():
    # “癌” 在词表里但长度 1，不参与匹配，避免误命中
    assert make_linker().link("我会不会得癌") == []


def test_punctuation_and_spaces_are_normalized():
    assert names("高血压 有哪些症状？") == [("高血压", "Disease")]


def test_vocabulary_size_counts_unique_keys():
    from contexts.medical_qa.domain.model import normalize_text

    unique = {
        normalize_text(name)
        for names in CATALOG.values()
        for name in names
        if len(normalize_text(name)) >= 2
    }
    unique |= {normalize_text(alias) for alias in ALIASES}
    assert make_linker().vocabulary_size == len(unique)


def test_dosage_stem_links_bare_drug_name():
    # 用户省略剂型时，回退到目录中最短的确定代表
    entity = make_linker().link("阿莫西林是哪个厂家生产的")[0]
    assert entity.label is EntityLabel.DRUG
    assert entity.name == "阿莫西林胶囊"
    assert entity.matched_text == "阿莫西林"
    assert entity.match == "contains"
    assert entity.score == 0.9


def test_exact_drug_name_wins_over_stem():
    entity = make_linker().link("阿莫西林胶囊怎么吃")[0]
    assert entity.name == "阿莫西林胶囊"
    assert entity.match == "exact"


def test_symptom_aliases_prefer_symptom_label():
    entities = make_linker().link("最近总是累、睡不好")
    by_name = {entity.name: entity for entity in entities}
    assert by_name["乏力"].label is EntityLabel.SYMPTOM
    assert by_name["失眠"].label is EntityLabel.SYMPTOM
    assert by_name["乏力"].match == "alias"


def test_labels_helper():
    assert make_linker().link_labels("高血压") == {EntityLabel.DISEASE}
