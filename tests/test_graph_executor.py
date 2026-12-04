"""P2：graph 模式（生成优先 + 模板兜底 + 执行前验证）。

验收点：
- 生成命中时不再查模板；生成空/失败才回落到模板。
- 验证或预演失败重试一次（带报错原文），两次失败后回落模板，仍无数据才 insufficient。
- 图谱故障只报错，**绝不改走文献**。
- 证据只有 graph，耗时按阶段记录。
"""

from __future__ import annotations

import pytest

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import (
    NL2CYPHER_FAILED_TEXT,
    GraphExecutor,
)
from contexts.medical_qa.domain.errors import GraphUnavailableError, InvalidQueryError
from contexts.medical_qa.domain.intent.classifier import Classification
from contexts.medical_qa.domain.intent.taxonomy import Intent
from contexts.medical_qa.domain.model import (
    AnswerStatus,
    Entity,
    EntityLabel,
    GraphQuery,
    GraphResult,
    GraphSchema,
)
from contexts.medical_qa.domain.strategy.mode import Mode

HEAD = ("name",)
HIT = GraphResult(rows=({"name": "头痛"}, {"name": "头晕"}), columns=HEAD)
EMPTY = GraphResult(rows=(), columns=HEAD)

SCHEMA = GraphSchema(
    labels=frozenset({"Disease", "Symptom", "Drug", "Food", "Check", "Department", "Producer"}),
    relations=frozenset(
        {
            "has_symptom",
            "acompany_with",
            "do_eat",
            "no_eat",
            "recommand_eat",
            "recommand_drug",
            "command_drug",
            "need_check",
            "belongs_to",
            "drugs_of",
        }
    ),
)


class StubLinker:
    def __init__(self, entities: list[Entity] | None = None) -> None:
        self.entities = entities or [Entity(name="高血压", label=EntityLabel.DISEASE)]

    def link(self, text: str) -> list[Entity]:
        return list(self.entities)


class StubClassifier:
    def __init__(self, classification: Classification) -> None:
        self.classification = classification

    def classify(self, question) -> Classification:
        return self.classification


class ScriptedGraph:
    """按脚本依次返回结果的图谱端口。"""

    def __init__(self, results) -> None:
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

    def healthy(self) -> bool:
        return True


class FakeInspector:
    def __init__(self, schema: GraphSchema | None = None, schema_error: Exception | None = None):
        self._schema = schema or SCHEMA
        self._schema_error = schema_error
        self.explain_calls = 0

    def schema(self) -> GraphSchema:
        if self._schema_error:
            raise self._schema_error
        return self._schema

    def explain(self, query: GraphQuery) -> None:
        self.explain_calls += 1


class FakePlanner:
    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, str | None, str | None]] = []

    def generate(self, question: str, *, name=None, names=None, hint=None) -> GraphQuery:
        self.calls.append((question, name, hint))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


GOOD_QUERY = GraphQuery(
    cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
    params={"name": "高血压", "limit": 20},
)


def make_executor(graph, planner=None, inspector=None, **kwargs) -> GraphExecutor:
    return GraphExecutor(
        StubLinker(kwargs.pop("entities", None)),
        StubClassifier(kwargs.pop("classification", None) or Classification(Intent.DISEASE_SYMPTOM, 0.9)),
        graph,
        inspector=inspector if inspector is not None else FakeInspector(),
        nl2cypher=planner,
        **kwargs,
    )


def ctx(text: str = "高血压有什么症状") -> ExecContext:
    return ExecContext(text=text, mode=Mode.GRAPH)


# --- 生成优先 ---


def test_generation_runs_before_template():
    planner = FakePlanner([GOOD_QUERY])
    graph = ScriptedGraph([HIT])
    answer = make_executor(graph, planner=planner).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert len(planner.calls) == 1
    # 生成成功就不查模板：除锚定探测外只发了一条查询
    assert sum(1 for q in graph.queries if q.intent != "ANCHOR_PROBE") == 1
    assert answer.graph_path == "nl2cypher"


def test_generation_hit_records_graph_timing():
    answer = make_executor(ScriptedGraph([HIT]), planner=FakePlanner([GOOD_QUERY])).run(ctx())
    assert "link" in answer.timings
    assert "graph" in answer.timings


def test_generated_answer_uses_intent_phrasing():
    # 生成的 Cypher 里确实有 has_symptom，就用「高血压的常见症状包括」这句
    answer = make_executor(ScriptedGraph([HIT]), planner=FakePlanner([GOOD_QUERY])).run(ctx())
    assert answer.text.startswith("高血压的常见症状包括：")


def test_generated_answer_falls_back_when_query_shape_differs():
    # 生成的是「推荐用药」，与 DISEASE_SYMPTOM 不符：退回通用句，不能说成症状
    other = GraphQuery(
        cypher="MATCH (d:Disease {name: $name})-[:recommand_drug]->(x:Drug) RETURN x.name AS name",
        params={"name": "高血压", "limit": 20},
    )
    answer = make_executor(ScriptedGraph([HIT]), planner=FakePlanner([other])).run(ctx())
    assert answer.text.startswith("根据知识图谱：")


def test_template_hit_records_graph_timing():
    answer = make_executor(ScriptedGraph([HIT])).run(ctx())
    assert "link" in answer.timings
    assert "graph" in answer.timings


def test_evidence_is_graph_only():
    answer = make_executor(ScriptedGraph([HIT])).run(ctx())
    assert answer.evidence
    assert {item.kind.value for item in answer.evidence} == {"graph"}


# --- 模板兜底 ---


def test_generation_empty_falls_back_to_template():
    planner = FakePlanner([GOOD_QUERY])
    graph = ScriptedGraph([EMPTY, HIT])
    answer = make_executor(graph, planner=planner).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert len(planner.calls) == 1
    assert len(graph.queries) == 2
    assert answer.graph_path == "template"
    assert "头痛" in answer.text


def test_open_question_goes_to_generation():
    planner = FakePlanner([GOOD_QUERY])
    classification = Classification(Intent.OPEN_QUESTION, 0.5)
    answer = make_executor(
        ScriptedGraph([HIT]), planner=planner, classification=classification
    ).run(ctx("高血压和糖尿病有什么关系"))
    assert len(planner.calls) == 1
    assert answer.status is AnswerStatus.OK


def test_retry_passes_previous_error_as_hint():
    planner = FakePlanner([InvalidQueryError("unknown relation(s): 导致"), GOOD_QUERY])
    executor = make_executor(ScriptedGraph([EMPTY, HIT]), planner=planner, max_retry=1)
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert len(planner.calls) == 2
    first_hint = planner.calls[0][2]
    second_hint = planner.calls[1][2]
    assert first_hint is None
    assert second_hint and "导致" in second_hint


def test_generation_failures_fall_back_then_insufficient():
    planner = FakePlanner([InvalidQueryError("bad"), InvalidQueryError("bad again")])
    answer = make_executor(ScriptedGraph([EMPTY, EMPTY]), planner=planner, max_retry=1).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    # 模板也没数据时，优先回报生成段的结论：问题出在查询构造，而不是「图谱里没有」
    assert answer.text == NL2CYPHER_FAILED_TEXT


def test_no_retry_when_disabled():
    planner = FakePlanner([InvalidQueryError("bad"), GOOD_QUERY])
    answer = make_executor(ScriptedGraph([EMPTY]), planner=planner, max_retry=0).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert len(planner.calls) == 1


def test_fabricated_relation_is_rejected_before_execution():
    bad = GraphQuery(
        cypher="MATCH (d:Disease)-[:caozhi]->(x:Symptom) RETURN x.name AS name",
        params={"limit": 20},
    )
    planner = FakePlanner([bad, bad])
    graph = ScriptedGraph([EMPTY])
    answer = make_executor(graph, planner=planner, max_retry=1).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    # 验证失败意味着根本没有进入执行阶段：只跑了模板那一次
    assert len(graph.queries) == 1


def test_explain_is_called_before_execution():
    inspector = FakeInspector()
    make_executor(ScriptedGraph([EMPTY, HIT]), planner=FakePlanner([GOOD_QUERY]), inspector=inspector).run(ctx())
    assert inspector.explain_calls == 1


def test_schema_unavailable_skips_check_with_note():
    inspector = FakeInspector(schema_error=GraphUnavailableError("db down"))
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(
        ScriptedGraph([EMPTY, HIT]), planner=planner, inspector=inspector
    ).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert any("结构校验" in note for note in answer.notes)


# --- 失败语义 ---


def test_graph_unavailable_is_error_not_rag():
    graph = ScriptedGraph([GraphUnavailableError("refused")])
    answer = make_executor(graph).run(ctx())
    assert answer.status is AnswerStatus.ERROR
    assert answer.evidence == ()
    # 不退化成文献证据
    assert all(item.kind.value == "graph" for item in answer.evidence)


def test_nl2cypher_execution_failure_is_error():
    planner = FakePlanner([GOOD_QUERY])
    graph = ScriptedGraph([EMPTY, GraphUnavailableError("down")])
    answer = make_executor(graph, planner=planner).run(ctx())
    assert answer.status is AnswerStatus.ERROR


def test_linker_failure_is_error():
    class BrokenLinker:
        def link(self, text):
            raise GraphUnavailableError("dead")

    executor = GraphExecutor(
        BrokenLinker(),
        StubClassifier(Classification(Intent.DISEASE_SYMPTOM, 0.9)),
        ScriptedGraph([HIT]),
    )
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.ERROR
    assert "实体链接" in answer.notes[0]


# --- 多跳 ---


def test_needs_producer_adds_one_hop():
    classification = Classification(
        Intent.DISEASE_DRUG, 0.9, signals={"needs_producer": True}
    )
    drug_hit = GraphResult(rows=({"name": "硝苯地平"},), columns=HEAD)
    producer_hit = GraphResult(rows=({"name": "某制药厂"},), columns=HEAD)
    graph = ScriptedGraph([drug_hit, producer_hit])
    answer = make_executor(graph, classification=classification).run(ctx("高血压吃什么药，哪个厂家生产"))
    assert answer.status is AnswerStatus.OK
    assert len(graph.queries) == 2
    assert graph.queries[1].intent == "DRUG_PRODUCER"
    assert "某制药厂" in answer.text


def test_no_producer_hop_without_signal():
    classification = Classification(Intent.DISEASE_DRUG, 0.9)
    drug_hit = GraphResult(rows=({"name": "硝苯地平"},), columns=HEAD)
    graph = ScriptedGraph([drug_hit, HIT])
    make_executor(graph, classification=classification).run(ctx("高血压吃什么药"))
    assert len(graph.queries) == 1


# --- 关闭兜底 ---


def test_allow_nl2cypher_false_returns_insufficient():
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(
        ScriptedGraph([EMPTY]), planner=planner, allow_nl2cypher=False
    ).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert planner.calls == []

def test_empty_property_is_insufficient_not_ok():
    """属性为空时状态必须是 insufficient：文案说没找到，徽标不能显示正常。"""
    row = GraphResult(rows=({'name': '无标题文档', 'desc': ''},), columns=('name', 'desc'))
    answer = make_executor(
        ScriptedGraph([row]),
        entities=[Entity(name='无标题文档', label=EntityLabel.DISEASE)],
        classification=Classification(Intent.DISEASE_DESC, 0.9),
    ).run(ctx('无标题文档是什么病'))
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert '暂时没有找到' in answer.text
