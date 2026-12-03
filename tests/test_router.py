from __future__ import annotations

from contexts.medical_qa.application.router import QuestionRouter
from contexts.medical_qa.domain.intent.classifier import Classification
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import Route


def classify(intent: Intent, multi_hop: bool = False, needs_document: bool = False) -> Classification:
    signals = {}
    if multi_hop:
        signals["multi_hop"] = True
    if needs_document:
        signals["needs_document"] = True
    return Classification(intent, 0.9, signals=signals)


def test_smalltalk_and_unsafe_are_direct():
    router = QuestionRouter()
    assert router.decide(classify(Intent.SMALLTALK)).route is Route.DIRECT
    assert router.decide(classify(Intent.UNSAFE)).route is Route.DIRECT


def test_open_question_goes_rag():
    assert QuestionRouter().decide(classify(Intent.OPEN_QUESTION)).route is Route.RAG


def test_fixed_question_goes_graph():
    assert QuestionRouter().decide(classify(Intent.DISEASE_SYMPTOM)).route is Route.GRAPH


def test_multi_hop_goes_agent():
    decision = QuestionRouter().decide(classify(Intent.DISEASE_COMPLICATION, multi_hop=True))
    assert decision.route is Route.AGENT
    assert decision.reason == "multi_hop_or_document"


def test_document_hint_goes_agent_when_available():
    assert QuestionRouter().decide(
        classify(Intent.DISEASE_DRUG, needs_document=True)
    ).route is Route.AGENT


def test_document_hint_goes_hybrid_without_agent():
    decision = QuestionRouter(agent_available=False).decide(
        classify(Intent.DISEASE_DRUG, needs_document=True)
    )
    assert decision.route is Route.HYBRID


# --- v1 路由表 ---


def test_v1_document_hint_goes_hybrid_even_with_agent():
    decision = QuestionRouter(strategy="v1").decide(
        classify(Intent.DISEASE_DRUG, needs_document=True)
    )
    assert decision.route is Route.HYBRID
    assert decision.reason == "document_hint_v1"


def test_v1_multi_hop_goes_agent():
    decision = QuestionRouter(strategy="v1").decide(
        classify(Intent.DISEASE_COMPLICATION, multi_hop=True)
    )
    assert decision.route is Route.AGENT
    assert decision.reason == "multi_hop_v1"


def test_v1_fixed_question_goes_graph():
    assert QuestionRouter(strategy="v1").decide(
        classify(Intent.DISEASE_SYMPTOM)
    ).route is Route.GRAPH


def test_v1_without_hybrid_does_not_route_to_hybrid():
    decision = QuestionRouter(strategy="v1", hybrid_available=False).decide(
        classify(Intent.DISEASE_DRUG, needs_document=True)
    )
    assert decision.route is Route.GRAPH


def test_v1_multi_hop_still_agent_when_document_absent():
    router = QuestionRouter(strategy="v1")
    assert router.decide(classify(Intent.DISEASE_DRUG, needs_document=True)).route is Route.HYBRID
    assert router.decide(classify(Intent.DISEASE_DRUG, multi_hop=True)).route is Route.AGENT


def test_unknown_strategy_falls_back_to_v0():
    decision = QuestionRouter(strategy="nonsense").decide(
        classify(Intent.DISEASE_DRUG, needs_document=True)
    )
    assert decision.reason == "multi_hop_or_document"
