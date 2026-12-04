from __future__ import annotations

from contexts.medical_qa.application.agent import MultiHopAgent
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import AnswerStatus, GraphResult, Question, Route
from tests.fake_ports import FakeLLM, make_linker


class IntentGraph:
    """按 intent 返回不同结果的假图谱。"""

    def __init__(self) -> None:
        self.intents: list[str] = []
        self.params: list[dict] = []

    def execute(self, query):
        self.intents.append(query.intent)
        self.params.append(dict(query.params))
        if query.intent == "DISEASE_DRUG":
            return GraphResult(rows=({"name": "感冒灵颗粒"}, {"name": "阿莫西林胶囊"}), columns=("name",))
        if query.intent == "DRUG_PRODUCER":
            return GraphResult(rows=({"name": f"{query.params['name']}的生产商"},), columns=("name",))
        if query.intent == "DISEASE_SYMPTOM":
            return GraphResult(rows=({"name": "乏力"}, {"name": "失眠"}), columns=("name",))
        if query.intent == "DISEASE_NO_EAT":
            return GraphResult(rows=({"name": "啤酒"},), columns=("name",))
        if query.intent == "DISEASE_DO_EAT":
            return GraphResult(rows=({"name": "鹅肉"},), columns=("name",))
        return GraphResult()

    def healthy(self) -> bool:
        return True


class StubRetriever:
    def __init__(self, hits=()):
        self.hits = list(hits)

    def search(self, query: str, *, top_k: int | None = None):
        return self.hits[: top_k or len(self.hits)]


def make_question(text: str) -> tuple[Question, object]:
    question = Question(original=text).with_entities(make_linker().link(text))
    classification = IntentClassifier().classify(question)
    return question, classification


def test_multi_hop_collects_drugs_and_producers():
    graph = IntentGraph()
    agent = MultiHopAgent(graph, retriever=None, llm=None)
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    assert classification.multi_hop is True

    answer = agent.answer(question, classification)
    assert graph.intents[0] == "DISEASE_DRUG"
    assert graph.intents.count("DRUG_PRODUCER") == 2
    assert "感冒灵颗粒" in answer.text
    assert len(answer.evidence) >= 3


def test_agent_uses_llm_for_composition():
    graph = IntentGraph()
    llm = FakeLLM("感冒可使用感冒灵颗粒等药物，具体厂家见资料[1]，请遵医嘱。")
    agent = MultiHopAgent(graph, retriever=None, llm=llm)
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert answer.text.startswith("感冒可使用")
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.AGENT


def test_agent_without_llm_still_answers():
    graph = IntentGraph()
    agent = MultiHopAgent(graph, retriever=None, llm=FakeLLM("x", available=False))
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert answer.degraded is True
    assert "用药参考" in answer.text


def test_agent_merges_document_evidence():
    from tests.test_rag_service import make_hit

    graph = IntentGraph()
    agent = MultiHopAgent(graph, retriever=StubRetriever([make_hit()]), llm=None)
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert any(e.kind.value == "document" for e in answer.evidence)


def test_agent_runs_alternate_intents_for_multi_question():
    graph = IntentGraph()
    agent = MultiHopAgent(graph, retriever=None, llm=None)
    question, classification = make_question(
        "最近总是累、睡不好，对应什么亚健康状态？该吃什么保健品或食物？有什么禁忌？"
    )
    assert classification.intent is Intent.DISEASE_SYMPTOM
    assert classification.multi_hop is True

    answer = agent.answer(question, classification)
    assert graph.intents[0] == "DISEASE_SYMPTOM"
    assert "DISEASE_NO_EAT" in graph.intents
    assert "DISEASE_DO_EAT" in graph.intents
    assert all(params.get("name") == "亚健康" for params in graph.params)
    assert "乏力" in answer.text
    assert "鹅肉" in answer.text
    assert "啤酒" in answer.text


def test_agent_marks_degraded_when_compose_fails():
    """模型配了但调用失败：状态必须是 degraded，且不能把整段文献原文倒出来。"""
    from tests.test_rag_service import make_hit

    llm = FakeLLM(raises=RuntimeError("boom"))
    agent = MultiHopAgent(IntentGraph(), retriever=StubRetriever([make_hit()]), llm=llm)
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.degraded is True
    assert "生成模型不可用" in answer.text
    assert len(answer.text) < 500


def test_agent_removes_invalid_citations():
    llm = FakeLLM("感冒可使用感冒灵颗粒[1]，具体请遵医嘱[9]。")
    agent = MultiHopAgent(IntentGraph(), retriever=None, llm=llm)
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert "[9]" not in answer.text
    assert "已移除 2 处无效的文献引用标注" in answer.text


def test_empty_facts_and_documents_is_insufficient_not_ok():
    """两段都空：正文是「没找到」的固定文案，状态必须是 insufficient。

    2026-12-04 修：DAG 兜底原来按「正文非空」判 ok，把「没找到」报成答上了，
    评测里会虚高有效回答率，也和主路径（工具循环）的状态不一致。
    """

    class EmptyGraph(IntentGraph):
        def execute(self, query):
            return GraphResult()

    agent = MultiHopAgent(EmptyGraph(), retriever=StubRetriever([]), llm=FakeLLM("不该被用到的正文"))
    question, classification = make_question("感冒吃什么药？这些药分别属于哪个厂家生产的？")
    answer = agent.answer(question, classification)
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.evidence == ()
