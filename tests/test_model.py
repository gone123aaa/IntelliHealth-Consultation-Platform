from __future__ import annotations

import pytest

from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    DocumentChunk,
    Entity,
    EntityLabel,
    Evidence,
    EvidenceKind,
    GraphResult,
    Question,
    Route,
    normalize_text,
)


def test_normalize_fullwidth_and_spaces():
    assert normalize_text("  高血压　有什么症状？ ") == "高血压 有什么症状"
    assert normalize_text("高血压有什么症状？？？") == "高血压有什么症状"
    assert normalize_text("") == ""


def test_question_requires_text():
    with pytest.raises(ValueError):
        Question(original="  ")
    with pytest.raises(ValueError):
        Question(original="")


def test_question_is_immutable_and_derives_normalized():
    q = Question(original="高血压有什么症状？")
    assert q.normalized == "高血压有什么症状"
    assert q.cache_key == q.normalized
    q2 = q.with_intent("DISEASE_SYMPTOM", 0.9)
    assert q.intent is None and q2.intent == "DISEASE_SYMPTOM"
    assert q2.confidence == 0.9


def test_question_entity_lookup():
    q = Question(original="高血压").with_entities(
        [Entity(name="高血压", label=EntityLabel.DISEASE)]
    )
    assert q.entity(EntityLabel.DISEASE).name == "高血压"
    assert q.entity(EntityLabel.SYMPTOM) is None


def test_entity_validation_and_coercion():
    e = Entity(name="咳嗽", label="Symptom")  # type: ignore[arg-type]
    assert e.label is EntityLabel.SYMPTOM
    assert e.matched_text == "咳嗽"
    with pytest.raises(ValueError):
        Entity(name=" ", label=EntityLabel.DISEASE)


def test_entity_is_hashable():
    a = Entity(name="感冒", label=EntityLabel.DISEASE)
    b = Entity(name="感冒", label=EntityLabel.DISEASE)
    assert len({a, b}) == 1


def test_answer_status_and_usable():
    assert Answer(text="x").status is AnswerStatus.OK
    assert Answer(text="x", status="degraded").status is AnswerStatus.DEGRADED
    assert Answer(text="x", status=AnswerStatus.ERROR).usable is False
    assert Answer(text="  ", status=AnswerStatus.OK).usable is False
    assert Answer(text="x", route="graph").route is Route.GRAPH


def test_answer_with_cache_keeps_original():
    a = Answer(text="x")
    assert a.with_cache(True).cached is True
    assert a.cached is False


def test_evidence_kind_coercion():
    assert Evidence(kind="graph", title="t").kind is EvidenceKind.GRAPH


def test_document_chunk_validation():
    with pytest.raises(ValueError):
        DocumentChunk(chunk_id="", text="x", source="s")
    with pytest.raises(ValueError):
        DocumentChunk(chunk_id="c", text="  ", source="s")


def test_graph_result_empty():
    assert GraphResult().empty is True
    assert GraphResult(rows=({"name": "a"},)).empty is False
