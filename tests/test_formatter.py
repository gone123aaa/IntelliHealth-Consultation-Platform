from __future__ import annotations

import pytest

from contexts.medical_qa.domain.graph.formatter import format_answer
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import AnswerStatus, Entity, EntityLabel, GraphResult


def disease(name: str = "高血压") -> Entity:
    return Entity(name=name, label=EntityLabel.DISEASE)


def rows(*names: str) -> GraphResult:
    return GraphResult(rows=tuple({"name": n} for n in names), columns=("name",))


def test_relation_answer_lists_items():
    answer = format_answer(Intent.DISEASE_SYMPTOM, disease(), rows("头痛", "头晕", "心悸"))
    assert "高血压" in answer.text
    assert "头痛、头晕、心悸" in answer.text
    assert answer.status is AnswerStatus.OK
    assert answer.evidence[0].kind.value == "graph"
    assert answer.evidence[0].title == "高血压"


def test_empty_result_is_insufficient_not_fabricated():
    answer = format_answer(Intent.DISEASE_SYMPTOM, disease("罕见病"), rows())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert "没有找到" in answer.text
    assert answer.usable is True


def test_list_at_limit_is_printed_in_full():
    # 展示上限 12（2026-12-04 从 30 降下来）：取多少列多少，不再「显示 12 条、说等 13 项」
    answer = format_answer(
        Intent.DISEASE_SYMPTOM, disease(), rows(*[f"症状{i}" for i in range(12)])
    )
    assert "等" not in answer.text
    assert answer.text.count("、") == 11


def test_list_beyond_limit_is_marked():
    answer = format_answer(
        Intent.DISEASE_SYMPTOM, disease(), rows(*[f"症状{i}" for i in range(13)])
    )
    assert "等 13 项" in answer.text


def test_truncated_list_carries_real_total():
    # 被截断时必须写出真实总数，否则「只列了 30 条」会被读成「只有 30 条」
    answer = format_answer(
        Intent.SYMPTOM_DISEASE,
        disease("腹痛"),
        rows(*[f"疾病{i}" for i in range(30)]),
        total=1001,
    )
    assert "共 1001 种" in answer.text
    assert "前 30 种" in answer.text
    assert "共 1001 种" in answer.evidence[0].detail


def test_property_answer():
    result = GraphResult(rows=({"name": "高血压", "cause": "遗传与环境共同作用"},))
    answer = format_answer(Intent.DISEASE_CAUSE, disease(), result)
    assert "相关因素" in answer.text
    assert "遗传与环境共同作用" in answer.text


def test_property_answer_handles_list_value():
    result = GraphResult(rows=({"name": "高血压", "cure_way": ["药物治疗", "生活方式干预"]},))
    answer = format_answer(Intent.DISEASE_CURE_WAY, disease(), result)
    assert "药物治疗、生活方式干预" in answer.text


def test_empty_property_is_insufficient():
    result = GraphResult(rows=({"name": "高血压", "easy_get": ""},))
    answer = format_answer(Intent.DISEASE_EASY_GET, disease(), result)
    assert answer.status is AnswerStatus.INSUFFICIENT


def test_long_property_is_clipped():
    result = GraphResult(rows=({"name": "高血压", "desc": "症" * 2000},))
    answer = format_answer(Intent.DISEASE_DESC, disease(), result)
    assert len(answer.text) < 800
    assert answer.text.endswith("……")


def test_relation_direction_wording():
    food = Entity(name="深海鱼", label=EntityLabel.FOOD)
    answer = format_answer(Intent.FOOD_DO_EAT_DISEASE, food, rows("高血压"))
    assert "深海鱼" in answer.text
    assert "适合" in answer.text


@pytest.mark.parametrize(
    "intent,label",
    [
        (Intent.DISEASE_NO_EAT, EntityLabel.DISEASE),
        (Intent.DISEASE_DO_EAT, EntityLabel.DISEASE),
        (Intent.DISEASE_CHECK, EntityLabel.DISEASE),
        (Intent.DRUG_PRODUCER, EntityLabel.DRUG),
        (Intent.CHECK_DISEASE, EntityLabel.CHECK),
    ],
)
def test_all_relation_intents_produce_text(intent, label):
    entity = Entity(name="测试实体", label=label)
    answer = format_answer(intent, entity, rows("结果一", "结果二"))
    assert answer.status is AnswerStatus.OK
    assert "结果一" in answer.text
