"""P2：召回链路抽取后，三个调用方共用同一份实现与同一个实例。

验收点（docs/08 §4、§8）：
- `GraphRecall.template()` / `natural()` 是 agent 工具的入口，返回 RecallResult 而不是各自拼查询。
- `GraphExecutor` 传 `recall=` 时不再自建（容器里 graph / hybrid 共用一个召回实例）。
- 共用实例后，门槛热改只改一处，两个执行器同时生效。
- `GraphSegment` 保留为 `RecallResult` 的兼容名。
"""

from __future__ import annotations

import pytest

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import GraphExecutor, GraphSegment
from contexts.medical_qa.application.graph_recall import GraphRecall, RecallResult
from contexts.medical_qa.domain.errors import GraphUnavailableError, InvalidQueryError
from contexts.medical_qa.domain.intent.classifier import Classification
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import (
    AnswerStatus,
    Entity,
    EntityLabel,
    GraphQuery,
    GraphResult,
    Route,
)
from contexts.medical_qa.domain.strategy.mode import Mode

HEAD = ("name",)
HIT = GraphResult(rows=({"name": "头痛"},), columns=HEAD)
EMPTY = GraphResult(rows=(), columns=HEAD)

GOOD_QUERY = GraphQuery(
    cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
    params={"name": "高血压"},
)


class StubLinker:
    def link(self, text: str) -> list[Entity]:
        return [Entity(name="高血压", label=EntityLabel.DISEASE)]


class StubClassifier:
    def __init__(self, intent: Intent = Intent.DISEASE_SYMPTOM) -> None:
        self._classification = Classification(intent, 0.9)

    def classify(self, question) -> Classification:
        return self._classification


class ScriptedGraph:
    def __init__(self, results=()) -> None:
        self.results = list(results)
        self.queries: list[GraphQuery] = []

    def execute(self, query: GraphQuery) -> GraphResult:
        self.queries.append(query)
        if not self.results:
            return EMPTY
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class StubPlanner:
    def __init__(self, query: GraphQuery | Exception) -> None:
        self.query = query
        self.calls = 0

    def generate(self, question: str, *, name=None, hint=None) -> GraphQuery:
        self.calls += 1
        if isinstance(self.query, Exception):
            raise self.query
        return self.query


def ctx(text: str = "高血压有什么症状") -> ExecContext:
    return ExecContext(text=text, mode=Mode.GRAPH)


def make_recall(graph, planner=None, *, gate_mode: int = 1, intent: Intent = Intent.DISEASE_SYMPTOM) -> GraphRecall:
    return GraphRecall(
        graph,
        linker=StubLinker(),
        classifier=StubClassifier(intent),
        planner=planner,
        gate_mode=gate_mode,
    )


def test_graph_segment_is_recall_result():
    # 兼容名：hybrid 与既有调用方仍按 GraphSegment 引用
    assert GraphSegment is RecallResult


def test_template_returns_formatted_text_and_evidence():
    recall = make_recall(ScriptedGraph([HIT]))
    result = recall.template(Intent.DISEASE_SYMPTOM, Entity(name="高血压", label=EntityLabel.DISEASE))
    assert result.status is AnswerStatus.OK
    assert "头痛" in result.text
    assert result.evidence and result.evidence[0].kind.value == "graph"
    assert result.empty is False


def test_template_marks_empty_without_formatting():
    recall = make_recall(ScriptedGraph([EMPTY]))
    result = recall.template(Intent.DISEASE_SYMPTOM, Entity(name="高血压", label=EntityLabel.DISEASE))
    assert result.empty is True
    assert result.text == ""


def test_natural_returns_names_and_reraises_validation_failure():
    recall = make_recall(ScriptedGraph([HIT]), StubPlanner(GOOD_QUERY))
    result = recall.natural("高血压有什么症状", "高血压")
    assert result.text == "头痛"
    assert result.path == "nl2cypher"

    # 工具入口不吞异常：失败原因要回填给模型，让它换问法
    recall = make_recall(ScriptedGraph([HIT]), StubPlanner(InvalidQueryError("bad cypher")))
    with pytest.raises(InvalidQueryError):
        recall.natural("高血压有什么症状", "高血压")


PROBE_HIT = GraphResult(rows=({"hit": 1},), columns=("hit",))


def test_generated_cypher_is_echoed_and_clipped():
    long_cypher = "MATCH (d:Disease) " + "WHERE d.name = $name " * 40 + "RETURN d.name AS name"
    recall = make_recall(
        ScriptedGraph([HIT, PROBE_HIT]),
        StubPlanner(GraphQuery(cypher=long_cypher, params={})),
        gate_mode=2,
    )
    result = recall.recall(ctx())
    assert result.path == "nl2cypher"
    assert result.status is AnswerStatus.OK
    assert result.cypher is not None
    assert len(result.cypher) <= 500
    assert result.cypher.endswith("…")


def test_template_path_has_no_cypher():
    result = make_recall(ScriptedGraph([HIT])).recall(ctx())
    assert result.path == "template"
    assert result.cypher is None


def test_generated_truncation_reports_real_total():
    # 生成结果打满上限时，抬 LIMIT 重跑一次数总数：不能把「只列了 30 条」说成「只有 30 条」
    rows = GraphResult(rows=tuple({"name": f"疾病{i}"} for i in range(30)), columns=HEAD)
    probe = GraphResult(rows=tuple({"name": f"疾病{i}"} for i in range(1001)), columns=HEAD)
    result = make_recall(ScriptedGraph([rows, probe]), StubPlanner(GOOD_QUERY), gate_mode=0).recall(ctx())
    assert result.status is AnswerStatus.OK
    assert "共 1001 种" in result.text
    assert "共 1001 种" in result.evidence[0].detail


def test_natural_reports_graph_failure_as_exception():
    recall = make_recall(ScriptedGraph([GraphUnavailableError("refused")]), StubPlanner(GOOD_QUERY))
    with pytest.raises(GraphUnavailableError):
        recall.natural("高血压有什么症状", "高血压")


def test_executor_reuses_given_recall_instead_of_building_one():
    graph = ScriptedGraph([HIT, HIT])
    recall = make_recall(graph)
    executor = GraphExecutor(recall=recall, llm=None)
    assert executor.collect(ctx()).status is AnswerStatus.OK
    assert len(graph.queries) == 1
    assert executor.collect(ctx()).status is AnswerStatus.OK
    assert executor.run(ctx()).route is Route.GRAPH


def test_gate_override_reaches_every_executor_sharing_the_recall():
    planner = StubPlanner(GOOD_QUERY)
    recall = make_recall(ScriptedGraph(), planner, gate_mode=1, intent=Intent.OPEN_QUESTION)
    graph_mode = GraphExecutor(recall=recall)
    hybrid_mode = GraphExecutor(recall=recall)

    # 一个召回实例，两个执行器：改一处两边同时生效
    graph_mode.apply_overrides(gate_mode=2)
    assert hybrid_mode._recall is graph_mode._recall
    blocked = hybrid_mode.collect(ctx("高血压有什么症状"))
    assert blocked.gate == "no_graph_intent"
    assert blocked.path == "none"
    assert planner.calls == 0  # 拦在生成之前，没有多付一次模型调用


def test_executor_without_recall_raises_clear_error():
    with pytest.raises(ValueError):
        GraphExecutor(llm=None)
