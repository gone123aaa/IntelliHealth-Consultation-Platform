"""P0：图谱资格判定（R1）与锚定校验（R3）。

验收点（docs/08 §5.3、§13.17）：
- R1 只写 meta：开放问法、比较问法、无锚点照常生成，判定结论用于解释；
- 锚定失败不再丢结果：`gate=unanchored`，答案照给；
- 门槛模式 0/1/2 只影响 meta 的写法（None / shadow:原因 / 原因）。
"""

from __future__ import annotations

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import (
    GATE_BLOCKED_TEXT,
    GraphExecutor,
)
from contexts.medical_qa.domain.graph.gate import (
    REASON_INTENT_ANCHOR,
    REASON_MULTI_ANCHOR,
    REASON_NO_ANCHOR,
    REASON_NO_GRAPH_INTENT,
    REASON_UNANCHORED,
    build_anchor_probe,
    decide,
)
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
PROBE_HIT = GraphResult(rows=({"hit": 1},), columns=("hit",))
PROBE_MISS = GraphResult(rows=({"hit": 0},), columns=("hit",))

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

GAO = Entity(name="高血压", label=EntityLabel.DISEASE)
TANG = Entity(name="糖尿病", label=EntityLabel.DISEASE)

GOOD_QUERY = GraphQuery(
    cypher="MATCH (d:Disease {name: $name})-[:has_symptom]->(x:Symptom) RETURN x.name AS name",
    params={"name": "高血压", "limit": 20},
)


class StubLinker:
    def __init__(self, entities):
        self.entities = list(entities)

    def link(self, text: str):
        return list(self.entities)


class StubClassifier:
    def __init__(self, classification: Classification) -> None:
        self.classification = classification

    def classify(self, question) -> Classification:
        return self.classification


class RoutingGraph:
    """按语句形态分流：锚定校验走 hit 脚本，其余按顺序取脚本。"""

    def __init__(self, results, probe=PROBE_HIT) -> None:
        self.results = list(results)
        self.probe = probe
        self.queries: list[GraphQuery] = []

    def execute(self, query: GraphQuery) -> GraphResult:
        self.queries.append(query)
        if "count(DISTINCT" in query.cypher:
            return self.probe
        if not self.results:
            return EMPTY
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def healthy(self) -> bool:
        return True


class FakeInspector:
    def schema(self) -> GraphSchema:
        return SCHEMA

    def explain(self, query: GraphQuery) -> None:
        return None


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


def make_executor(graph, planner=None, *, entities=None, classification=None, **kwargs):
    return GraphExecutor(
        StubLinker(entities if entities is not None else [GAO]),
        StubClassifier(classification or Classification(Intent.DISEASE_SYMPTOM, 0.9)),
        graph,
        inspector=FakeInspector(),
        nl2cypher=planner,
        **kwargs,
    )


def ctx(text: str = "高血压有什么症状") -> ExecContext:
    return ExecContext(text=text, mode=Mode.GRAPH)


# --- R1 资格判定 ---


def test_intent_anchor_is_allowed():
    decision = decide(Intent.DISEASE_SYMPTOM, [GAO])
    assert decision.allowed is True
    assert decision.reason == REASON_INTENT_ANCHOR
    assert decision.anchors == (GAO,)


def test_two_anchors_are_allowed_with_multi_anchor_reason():
    # 多锚点（交集 / 比较）单列一个原因，便于统计「这类问题占多少」
    decision = decide(Intent.OPEN_QUESTION, [GAO, TANG])
    assert decision.allowed is True
    assert decision.reason == REASON_MULTI_ANCHOR
    assert decision.anchors == (GAO, TANG)


def test_single_anchor_open_question_is_blocked():
    decision = decide(Intent.OPEN_QUESTION, [GAO])
    assert decision.allowed is False
    assert decision.reason == REASON_NO_GRAPH_INTENT


def test_no_anchor_is_blocked():
    decision = decide(Intent.OPEN_QUESTION, [])
    assert decision.allowed is False
    assert decision.reason == REASON_NO_ANCHOR


def test_graph_intent_without_subject_entity_has_no_anchor():
    # 疾病-症状需要 Disease 主体，只链到药品时不能按意图锚点放行
    decision = decide(Intent.DISEASE_SYMPTOM, [Entity(name="阿莫西林胶囊", label=EntityLabel.DRUG)])
    assert decision.allowed is False
    assert decision.reason == REASON_NO_GRAPH_INTENT


# --- R3 锚定校验查询 ---


def test_anchor_probe_uses_label_and_parameters():
    query = build_anchor_probe(GAO, ["头痛", "头晕"])
    assert "MATCH (a:Disease {name: $name})" in query.cypher
    assert query.params["name"] == "高血压"
    assert query.params["rows"] == ["头痛", "头晕"]
    assert query.cypher.upper().endswith("LIMIT 1")


# --- 执行器：三种门槛模式 ---


def test_gate_off_keeps_old_behaviour():
    planner = FakePlanner([GOOD_QUERY])
    graph = RoutingGraph([HIT])
    answer = make_executor(
        graph, planner, classification=Classification(Intent.OPEN_QUESTION, 0.3), gate_mode=0
    ).run(ctx("高血压会遗传吗"))
    assert len(planner.calls) == 1
    assert answer.graph_path == "nl2cypher"
    assert answer.gate is None
    assert not any("count(DISTINCT" in query.cypher for query in graph.queries)


def test_gate_on_still_generates_open_question():
    # 2026-12 起门禁后置：判为「超范围」的问题照样先跑生成，判定只写进 meta
    planner = FakePlanner([GOOD_QUERY])
    graph = RoutingGraph([HIT])
    answer = make_executor(
        graph,
        planner,
        classification=Classification(Intent.OPEN_QUESTION, 0.3),
        gate_mode=2,
    ).run(ctx("高血压会遗传吗"))
    assert len(planner.calls) == 1
    assert answer.status is AnswerStatus.OK
    assert answer.graph_path == "nl2cypher"
    assert answer.gate == REASON_NO_GRAPH_INTENT


def test_gate_shadow_still_answers_but_records_would_block():
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(
        RoutingGraph([HIT]),
        planner,
        classification=Classification(Intent.OPEN_QUESTION, 0.3),
        gate_mode=1,
    ).run(ctx("高血压会遗传吗"))
    assert len(planner.calls) == 1
    assert answer.status is AnswerStatus.OK
    assert answer.gate == f"shadow:{REASON_NO_GRAPH_INTENT}"


def test_unanchored_result_is_kept_but_flagged():
    # 探针是「标记可疑」，不是「一票否决」：链接器自己会把两个病并成一个名字，
    # 一票否决等于把它的错误放大成用户的损失
    planner = FakePlanner([GOOD_QUERY])
    graph = RoutingGraph([HIT], probe=PROBE_MISS)
    answer = make_executor(graph, planner, gate_mode=2).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.gate == REASON_UNANCHORED
    assert any("没能" in note for note in answer.notes)


def test_anchor_probe_cost_is_recorded():
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(RoutingGraph([HIT]), planner, gate_mode=2).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert "verify" in answer.timings
