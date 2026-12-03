"""规则多跳计划：意图 + 实体 → 查询序列。"""

from __future__ import annotations

from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import Entity, EntityLabel
from contexts.medical_qa.domain.strategy.plan import HopSpec, plan_hops, producer_hops

D = Entity(name="高血压", label=EntityLabel.DISEASE)
S = Entity(name="头痛", label=EntityLabel.SYMPTOM)
R = Entity(name="硝苯地平", label=EntityLabel.DRUG)


def test_primary_intent_produces_one_hop():
    hops = plan_hops(Intent.DISEASE_SYMPTOM, [], [D, S])
    assert hops == (HopSpec(Intent.DISEASE_SYMPTOM, D),)


def test_alternates_are_appended_in_order():
    hops = plan_hops(
        Intent.DISEASE_SYMPTOM,
        [Intent.DISEASE_DRUG],
        [D, S, R],
    )
    assert [hop.intent for hop in hops] == [Intent.DISEASE_SYMPTOM, Intent.DISEASE_DRUG]


def test_duplicate_intents_are_collapsed():
    hops = plan_hops(Intent.DISEASE_SYMPTOM, [Intent.DISEASE_SYMPTOM], [D])
    assert len(hops) == 1


def test_same_name_different_label_keeps_only_first_hop():
    # 「腹痛」既是症状又是病名：主意图在症状侧，就不再补病名侧那一跳，
    # 否则回答里会先列「腹痛关联的病」再接一段「腹痛的症状」
    symptom = Entity(name="腹痛", label=EntityLabel.SYMPTOM)
    disease = Entity(name="腹痛", label=EntityLabel.DISEASE)
    hops = plan_hops(Intent.SYMPTOM_DISEASE, [Intent.DISEASE_SYMPTOM], [symptom, disease])
    assert [hop.intent for hop in hops] == [Intent.SYMPTOM_DISEASE]


def test_non_graph_intent_produces_nothing():
    assert plan_hops(Intent.OPEN_QUESTION, [], [D]) == ()


def test_missing_entity_skips_hop():
    assert plan_hops(Intent.DISEASE_SYMPTOM, [], [S]) == ()


def test_max_hops_is_enforced():
    hops = plan_hops(
        Intent.DISEASE_SYMPTOM,
        [Intent.DISEASE_DRUG, Intent.DISEASE_CHECK, Intent.DISEASE_PREVENT],
        [D, S, R],
        max_hops=2,
    )
    assert len(hops) == 2


def test_producer_hops_dedupes_and_limits():
    hops = producer_hops(["硝苯地平", "硝苯地平", "氨氯地平", "缬沙坦"], max_drugs=2)
    assert [hop.entity.name for hop in hops] == ["硝苯地平", "氨氯地平"]
    assert all(hop.intent is Intent.DRUG_PRODUCER for hop in hops)


def test_producer_hops_empty_when_no_drug_names():
    assert producer_hops([]) == ()


def test_hop_key_is_intent_plus_name():
    hop = HopSpec(Intent.DISEASE_SYMPTOM, D)
    assert hop.key == ("DISEASE_SYMPTOM", "高血压")
