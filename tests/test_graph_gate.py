"""P0：图谱资格门槛（R1）与锚定校验（R3）。

验收点（docs/08 §5.3、§13.6）：
- R1：只放行「图谱意图 + 主体实体」；开放问法、比较问法、无锚点一律拦下。
- 影子模式（1）：照常生成，只把结论写进 gate，不改变答案。
- 开启模式（2）：被拦时不调用模型、直接依据不足；结果未锚定同样拒绝。
"""

from __future__ import annotations

from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.executor.graph_executor import (
    ANCHOR_FAILED_TEXT,
    GATE_BLOCKED_TEXT,
    GraphExecutor,
)
from contexts.medical_qa.domain.graph.gate import (
    REASON_INTENT_ANCHOR,
    REASON_MULTI_ANCHOR,
    REASON_NO_ANCHOR,
    REASON_NO_GRAPH_INTENT,
    REASON_RESULT_NOT_ANCHORED,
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
    # 2026-12-04 起：多锚点不再一票否决，交给生成 + 形状校验（V10）与逐锚点锚定；
    # 灰度首轮那 2 道「A 和 B」比较题会在形状校验那步被丢掉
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


def test_gate_on_blocks_open_question():
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(
        RoutingGraph([EMPTY]),
        planner,
        classification=Classification(Intent.OPEN_QUESTION, 0.3),
        gate_mode=2,
    ).run(ctx("高血压会遗传吗"))
    assert planner.calls == []
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.text == GATE_BLOCKED_TEXT
    assert answer.graph_path == "none"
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


def test_gate_on_rejects_unanchored_result():
    planner = FakePlanner([GOOD_QUERY])
    graph = RoutingGraph([HIT], probe=PROBE_MISS)
    answer = make_executor(graph, planner, gate_mode=2).run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.text == ANCHOR_FAILED_TEXT
    assert answer.gate == REASON_RESULT_NOT_ANCHORED


def test_gate_shadow_keeps_unanchored_result_but_flags_it():
    planner = FakePlanner([GOOD_QUERY])
    graph = RoutingGraph([HIT], probe=PROBE_MISS)
    answer = make_executor(graph, planner, gate_mode=1).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.gate == f"shadow:{REASON_RESULT_NOT_ANCHORED}"


def test_anchor_probe_cost_is_recorded():
    planner = FakePlanner([GOOD_QUERY])
    answer = make_executor(RoutingGraph([HIT]), planner, gate_mode=2).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert "verify" in answer.timings
