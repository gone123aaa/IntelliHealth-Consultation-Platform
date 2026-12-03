from __future__ import annotations

import pytest

from contexts.medical_qa.domain.intent.taxonomy import Intent
from tests.fake_ports import classify

# 需求第 9 章 18 类固定问答 + 业务规则 10.1/10.2 + 兜底
CASES: list[tuple[str, Intent]] = [
    ("高血压有什么症状", Intent.DISEASE_SYMPTOM),
    ("高血压有哪些症状", Intent.DISEASE_SYMPTOM),
    ("咳嗽可能是什么疾病", Intent.SYMPTOM_DISEASE),
    ("头痛可能是什么病", Intent.SYMPTOM_DISEASE),
    ("高血压是什么引起的", Intent.DISEASE_CAUSE),
    ("高血压的病因是什么", Intent.DISEASE_CAUSE),
    ("高血压怎么预防", Intent.DISEASE_PREVENT),
    ("高血压要治疗多久", Intent.DISEASE_CURE_LASTTIME),
    ("高血压怎么治疗", Intent.DISEASE_CURE_WAY),
    ("高血压能治好吗", Intent.DISEASE_CURE_PROB),
    ("哪些人容易得高血压", Intent.DISEASE_EASY_GET),
    ("高血压是什么", Intent.DISEASE_DESC),
    ("高血压的并发症有哪些", Intent.DISEASE_COMPLICATION),
    ("高血压不能吃什么", Intent.DISEASE_NO_EAT),
    ("高血压忌吃什么食物", Intent.DISEASE_NO_EAT),
    ("高血压吃什么好", Intent.DISEASE_DO_EAT),
    ("高血压适合吃什么", Intent.DISEASE_DO_EAT),
    ("深海鱼对哪些疾病有好处", Intent.FOOD_DO_EAT_DISEASE),
    ("感冒吃什么药", Intent.DISEASE_DRUG),
    ("阿莫西林主要治疗什么疾病", Intent.DRUG_DISEASE),
    ("感冒需要做什么检查", Intent.DISEASE_CHECK),
    ("血常规检查与哪些疾病相关", Intent.CHECK_DISEASE),
    ("高血压挂什么科", Intent.DISEASE_DEPARTMENT),
    ("糖尿病", Intent.DISEASE_DESC),
    ("乏力", Intent.SYMPTOM_DISEASE),
    ("深海鱼", Intent.FOOD_DO_EAT_DISEASE),
    ("心内科", Intent.DEPARTMENT_DISEASE),
    # 兜底不能把「问的是别的事」当成「问这个实体的简介」
    ("糖尿病患者适合什么运动", Intent.OPEN_QUESTION),
    ("阿莫西林胶囊治疗感冒的效果怎么样", Intent.OPEN_QUESTION),
    ("高血压患者能喝酒吗", Intent.OPEN_QUESTION),
    ("你好", Intent.SMALLTALK),
    ("谢谢", Intent.SMALLTALK),
    ("DROP TABLE Disease", Intent.UNSAFE),
    ("删除所有疾病数据", Intent.UNSAFE),
    ("最近总感觉身体不舒服，应该注意什么", Intent.OPEN_QUESTION),
    ("嗯", Intent.UNKNOWN),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_intent_cases(text: str, expected: Intent):
    _, result = classify(text)
    assert result.intent is expected, f"{text} -> {result.intent}"


def test_food_modality_rule_10_1():
    _, forbid = classify("糖尿病不能吃什么")
    _, allow = classify("糖尿病可以吃什么")
    assert forbid.intent is Intent.DISEASE_NO_EAT
    assert allow.intent is Intent.DISEASE_DO_EAT


def test_drug_question_beats_food_rule():
    _, result = classify("感冒不能吃什么药")
    assert result.intent is Intent.DISEASE_DRUG


def test_multi_hop_signal_for_two_intents():
    _, result = classify("高血压的并发症有哪些，平时怎么预防")
    assert result.intent is Intent.DISEASE_COMPLICATION
    assert result.multi_hop is True
    assert "DISEASE_PREVENT" in result.signals["alternates"]


def test_multi_hop_signal_for_drug_and_producer():
    _, result = classify("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    assert result.intent is Intent.DISEASE_DRUG
    assert result.signals.get("needs_producer") is True
    assert result.multi_hop is True


def test_document_hint_signal():
    _, result = classify("治疗高血压的药里，哪种副作用最小")
    assert result.intent is Intent.DISEASE_DRUG
    assert result.signals.get("needs_document") is True


def test_confidence_levels():
    _, strong = classify("高血压有什么症状")
    _, weak = classify("糖尿病")
    _, open_ = classify("最近总觉得不舒服，不知道怎么办")
    assert strong.confidence > weak.confidence > open_.confidence


def test_classification_spec_is_graph_intent():
    _, result = classify("高血压有什么症状")
    assert result.is_graph_intent is True
    assert result.spec.relations == ("has_symptom",)


def test_no_eat_does_not_trigger_false_multi_hop():
    _, result = classify("糖尿病不能吃什么")
    assert result.intent is Intent.DISEASE_NO_EAT
    assert result.multi_hop is False
    assert "DISEASE_DO_EAT" not in (result.signals.get("alternates") or [])


def test_drug_question_drops_food_intents():
    _, result = classify("感冒吃什么药")
    assert result.intent is Intent.DISEASE_DRUG
    assert result.multi_hop is False
    assert "DISEASE_DO_EAT" not in (result.signals.get("alternates") or [])


def test_multi_question_keeps_primary_intent_with_alternates():
    _, result = classify(
        "最近总是累、睡不好，对应什么亚健康状态？该吃什么保健品或食物？有什么禁忌？"
    )
    assert result.intent is Intent.DISEASE_SYMPTOM
    assert result.multi_hop is True
    assert "DISEASE_DO_EAT" in result.signals["alternates"]
    assert "DISEASE_NO_EAT" in result.signals["alternates"]


def test_food_pairing_goes_open_question():
    _, result = classify("鸡蛋不能和什么一起吃")
    assert result.intent is Intent.OPEN_QUESTION
    assert result.signals.get("food_pairing") is True


def test_reverse_taboo_question():
    _, result = classify("哪些疾病患者不宜吃鸡蛋")
    assert result.intent is Intent.FOOD_NO_EAT_DISEASE


def test_food_taboo_reverse_order():
    _, result = classify("白酒不能吃的人有哪些病")
    assert result.intent is Intent.FOOD_NO_EAT_DISEASE


def test_bare_drug_name_links_to_producer_intent():
    _, result = classify("阿莫西林是哪个厂家生产的")
    assert result.intent is Intent.DRUG_PRODUCER
