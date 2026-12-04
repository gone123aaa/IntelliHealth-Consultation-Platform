"""工具注册表：三个工具的行为与错误包装。"""

from __future__ import annotations

from dataclasses import replace

from contexts.medical_qa.application.graph_recall import GraphRecall
from contexts.medical_qa.application.tools import TOOL_SPECS, ToolBox
from contexts.medical_qa.domain.errors import GraphUnavailableError
from contexts.medical_qa.domain.model import GraphQuery, GraphResult
from contexts.medical_qa.domain.strategy.mode import Mode  # noqa: F401  (保持导入风格一致)
from tests.fake_ports import FakeGraph
from tests.test_rag_service import StubRetriever, make_hit

HIT = GraphResult(rows=({"name": "头痛"}, {"name": "头晕"}), columns=("name",))
EMPTY = GraphResult(rows=(), columns=("name",))


class StubPlanner:
    def __init__(self, query: GraphQuery | Exception):
        self.query = query
        self.calls = 0

    def generate(self, question: str, *, name=None, names=None, hint=None) -> GraphQuery:
        self.calls += 1
        if isinstance(self.query, Exception):
            raise self.query
        return self.query


class StubInspector:
    def __init__(self, schema=None, raises: Exception | None = None):
        self._schema = schema
        self._raises = raises
        self.explain_calls = 0

    def schema(self):
        if self._raises:
            raise self._raises
        return self._schema

    def explain(self, query):
        self.explain_calls += 1


class ProbeAwareGraph:
    """锚定探针返回命中，其余查询转给内部图谱。

    `nl2cypher` 工具现在要求结果挂在实体上，探针查询单独识别（intent=ANCHOR_PROBE）。
    """

    def __init__(self, inner) -> None:
        self.inner = inner

    def execute(self, query):
        if query.intent == "ANCHOR_PROBE":
            return GraphResult(rows=({"hit": 1},), columns=("hit",))
        return self.inner.execute(query)

    def healthy(self) -> bool:
        return True


def make_box(graph=None, retriever=None, planner=None, inspector=None) -> ToolBox:
    target = ProbeAwareGraph(graph or FakeGraph(rows=HIT.rows, columns=HIT.columns))
    return ToolBox(
        target,
        retriever,
        recall=GraphRecall(target, planner=planner, inspector=inspector),
    )


def test_specs_expose_three_tools():
    names = [spec["function"]["name"] for spec in TOOL_SPECS]
    # 药品→厂商关系已写进 SYSTEM 提示词，工具随之收成三个（见 tools.py 模块 docstring）
    assert names == ["graph_template", "nl2cypher", "doc_search"]


def test_graph_template_returns_text_and_evidence():
    outcome = make_box().call("graph_template", {"intent": "DISEASE_SYMPTOM", "entity": "高血压"})
    assert outcome.ok
    assert "头痛" in outcome.text
    assert outcome.evidence and outcome.evidence[0].kind.value == "graph"


def test_graph_template_rejects_unknown_intent():
    outcome = make_box().call("graph_template", {"intent": "DROP_TABLE", "entity": "高血压"})
    assert outcome.ok is False
    assert outcome.note == "bad_intent"


def test_graph_template_requires_entity():
    outcome = make_box().call("graph_template", {"intent": "DISEASE_SYMPTOM"})
    assert outcome.ok is False
    assert outcome.note == "missing_entity"


def test_graph_template_empty_result_is_not_error():
    # 实体在图谱里（存在性探测能查到），但这条关系没有数据 → 这是「空结果」不是「错」
    class KnownEntityGraph(FakeGraph):
        def execute(self, query):
            if "RETURN 1 AS hit" in query.cypher:
                return GraphResult(rows=({"hit": 1},), columns=("hit",))
            return GraphResult(rows=(), columns=("name",))

    box = make_box(graph=KnownEntityGraph(rows=(), columns=("name",)))
    outcome = box.call("graph_template", {"intent": "DISEASE_SYMPTOM", "entity": "高血压"})
    assert outcome.ok is True
    assert outcome.note == "empty"


def test_graph_template_unknown_entity_is_actionable():
    # 实体本身不在图谱里：告诉模型「换名称或换工具」，而不是一句冷冰冰的「没有数据」
    box = make_box(graph=FakeGraph(rows=(), columns=("name",)))
    outcome = box.call("graph_template", {"intent": "DISEASE_SYMPTOM", "entity": "黄连"})
    assert outcome.ok is False
    assert outcome.note == "entity_not_found"
    assert "黄连" in outcome.text
    assert "doc_search" in outcome.text


def test_nl2cypher_rejects_unknown_entity_before_generating():
    # 不在册的实体不该走到「生成 Cypher 再被校验拒」那条路：连生成器都不该被调用
    planner = StubPlanner(GraphQuery(cypher="MATCH (n) RETURN n.name AS name", params={}))
    box = make_box(graph=FakeGraph(rows=(), columns=("name",)), planner=planner)
    outcome = box.call("nl2cypher", {"question": "黄连有什么功效", "entity": "黄连"})
    assert outcome.ok is False
    assert outcome.note == "entity_not_found"
    assert planner.calls == 0


def test_doc_search_formats_numbered_snippets():
    box = make_box(retriever=StubRetriever([make_hit()]))
    outcome = box.call("doc_search", {"query": "高血压 限盐", "top_k": 2})
    assert outcome.ok
    assert "[1]" in outcome.text
    assert outcome.evidence[0].kind.value == "document"


def test_doc_search_without_retriever_is_error():
    outcome = make_box().call("doc_search", {"query": "高血压"})
    assert outcome.ok is False
    assert outcome.note == "no_retriever"


def test_doc_search_empty_hits():
    box = make_box(retriever=StubRetriever([]))
    outcome = box.call("doc_search", {"query": "不存在的问题"})
    assert outcome.ok is True
    assert outcome.note == "empty"


def test_doc_search_drops_low_score_dense_hits():
    """模型自造的短 query 会命中「治疗 / 用药」这类泛词，工具侧单独设门槛把它挡掉。"""
    weak = replace(make_hit("c1"), score=0.5, retriever="dense")
    strong = replace(make_hit("c2"), score=0.7, retriever="dense")
    box = make_box(retriever=StubRetriever([weak, strong]))
    outcome = box.call("doc_search", {"query": "某病 治疗 用药"})
    assert outcome.ok
    assert len(outcome.evidence) == 1
    assert outcome.evidence[0].detail.startswith("[1]")


def test_doc_search_all_below_threshold_is_empty_not_error():
    weak = replace(make_hit("c1"), score=0.4, retriever="dense")
    box = make_box(retriever=StubRetriever([weak]))
    outcome = box.call("doc_search", {"query": "某病"})
    assert outcome.ok is True
    assert outcome.note == "empty"


def test_doc_search_keeps_bm25_fallback_hits():
    """BM25 兜底的分数量纲不同，不套同一个门槛。"""
    sparse = replace(make_hit("c1"), score=0.02, retriever="bm25")
    box = make_box(retriever=StubRetriever([sparse]))
    outcome = box.call("doc_search", {"query": "某病"})
    assert outcome.ok
    assert len(outcome.evidence) == 1


def test_removed_tool_is_reported_as_unknown():
    # drug_producer 已删除（关系写进提示词）：模型若还按旧习惯调用，要拿到明确的未知工具提示
    outcome = make_box().call("drug_producer", {"drug": "硝苯地平"})
    assert outcome.ok is False
    assert outcome.note == "unknown_tool"


def test_nl2cypher_without_planner_is_error():
    outcome = make_box().call("nl2cypher", {"question": "高血压和糖尿病的关系"})
    assert outcome.ok is False
    assert outcome.note == "no_planner"


def test_nl2cypher_runs_and_returns_names():
    query = GraphQuery(
        cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        params={"name": "高血压"},
    )
    outcome = make_box(planner=StubPlanner(query)).call(
        "nl2cypher", {"question": "高血压有什么症状", "entity": "高血压"}
    )
    assert outcome.ok
    assert "头痛" in outcome.text
    assert outcome.path == "nl2cypher"


def test_nl2cypher_requires_entity_for_anchor_check():
    query = GraphQuery(
        cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        params={"name": "高血压"},
    )
    planner = StubPlanner(query)
    outcome = make_box(planner=planner).call("nl2cypher", {"question": "高血压有什么症状"})
    assert outcome.ok is False
    assert outcome.note == "missing_entity"
    assert planner.calls == 0  # 没有锚定基准就不值得花一次模型调用


def test_nl2cypher_discards_result_that_is_not_anchored():
    class UnanchoredGraph(ProbeAwareGraph):
        def execute(self, query):
            if query.intent == "ANCHOR_PROBE":
                return GraphResult(rows=({"hit": 0},), columns=("hit",))
            return self.inner.execute(query)

    query = GraphQuery(
        cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
        params={"name": "高血压"},
    )
    unanchored = UnanchoredGraph(FakeGraph(rows=HIT.rows, columns=HIT.columns))
    box = ToolBox(unanchored, recall=GraphRecall(unanchored, planner=StubPlanner(query)))
    outcome = box.call("nl2cypher", {"question": "高血压有什么症状", "entity": "高血压"})
    assert outcome.ok is False
    assert outcome.note == "unanchored"
    assert "不可信" in outcome.text
    assert outcome.evidence == ()


def test_nl2cypher_rejects_fabricated_relation():
    from contexts.medical_qa.domain.model import GraphSchema

    schema = GraphSchema(labels=frozenset({"Disease"}), relations=frozenset({"has_symptom"}))
    bad = GraphQuery(
        cypher="MATCH (d:Disease)-[:caozhi]->(x:Symptom) RETURN x.name AS name",
        params={},
    )
    outcome = make_box(planner=StubPlanner(bad), inspector=StubInspector(schema)).call(
        "nl2cypher", {"question": "高血压靠什么导致", "entity": "高血压"}
    )
    assert outcome.ok is False
    assert outcome.note == "invalid_query"


def test_unknown_tool_is_reported_not_raised():
    outcome = make_box().call("rm_rf", {})
    assert outcome.ok is False
    assert outcome.note == "unknown_tool"


def test_graph_failure_is_wrapped_as_text():
    class BrokenGraph:
        def execute(self, query):
            raise GraphUnavailableError("refused")

        def healthy(self):
            return False

    outcome = make_box(graph=BrokenGraph()).call(
        "graph_template", {"intent": "DISEASE_SYMPTOM", "entity": "高血压"}
    )
    assert outcome.ok is False
    assert "知识库" in outcome.text or "错误" in outcome.text
