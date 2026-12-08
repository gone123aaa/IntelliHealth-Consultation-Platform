"""P4：agent 模式（模型自主工具调用）。"""

from __future__ import annotations

import time

from contexts.medical_qa.application.executor.agent_executor import (
    INSUFFICIENT_TEXT,
    SYSTEM,
    AgentExecutor,
    _drop_retrieval_narration,
    _drop_tool_markup,
)
from contexts.medical_qa.application.executor.base import ExecContext
from contexts.medical_qa.application.tools import ToolOutcome
from contexts.medical_qa.domain.errors import LLMUnavailableError
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    Evidence,
    EvidenceKind,
    Route,
    ToolRequest,
    ToolTurn,
)
from contexts.medical_qa.domain.strategy.mode import Mode


def ctx(text: str = "高血压吃什么药，哪个厂家生产") -> ExecContext:
    return ExecContext(text=text, mode=Mode.AGENT)


class ScriptedToolLLM:
    available = True

    def __init__(self, turns) -> None:
        self.turns = list(turns)
        self.calls = 0
        self.timeouts: list[float | None] = []
        self.tool_counts: list[int] = []

    def complete_with_tools(self, system, messages, tools, *, temperature=None, timeout_s=None):
        self.calls += 1
        self.timeouts.append(timeout_s)
        self.tool_counts.append(len(tools))
        if not self.turns:
            return ToolTurn(content="")
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class StubToolBox:
    def __init__(self, outcomes: dict[str, ToolOutcome] | None = None) -> None:
        self.outcomes = outcomes or {}
        self.calls: list[tuple[str, dict]] = []

    def specs(self):
        return ({"type": "function", "function": {"name": "doc_search"}},)

    def call(self, name, args):
        self.calls.append((name, dict(args or {})))
        return self.outcomes.get(name, ToolOutcome(text="工具结果"))


GRAPH_EVIDENCE = Evidence(kind=EvidenceKind.GRAPH, title="高血压", detail="疾病-药品")
DOC_EVIDENCE = Evidence(kind=EvidenceKind.DOCUMENT, title="指南", detail="[1] 第2页", source="a.pdf")

CALL_TURN = ToolTurn(
    content="",
    calls=(ToolRequest(name="graph_template", args={"intent": "DISEASE_DRUG", "entity": "高血压"}, call_id="c1"),),
)
ANSWER_TURN = ToolTurn(content="高血压常用药包括硝苯地平，注意遵医嘱。")


def make_executor(turns, outcomes=None, **kwargs) -> AgentExecutor:
    return AgentExecutor(
        ScriptedToolLLM(turns),
        StubToolBox(outcomes),
        **kwargs,
    )


# --- 正常路径 ---


def test_one_tool_call_then_answer():
    box_outcomes = {"graph_template": ToolOutcome(text="硝苯地平", evidence=(GRAPH_EVIDENCE,))}
    executor = AgentExecutor(
        ScriptedToolLLM([CALL_TURN, ANSWER_TURN]), StubToolBox(box_outcomes)
    )
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.AGENT
    assert answer.mode == "agent"
    assert len(answer.trace) == 1
    assert answer.trace[0].tool == "graph_template"
    assert answer.trace[0].ok is True
    assert answer.evidence[0].kind is EvidenceKind.GRAPH
    assert "硝苯地平" in answer.text


def test_direct_answer_without_tools():
    executor = make_executor([ANSWER_TURN])
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.trace == ()
    assert answer.evidence == ()


def test_two_tool_calls_are_recorded_in_order():
    # 药品→厂商现在是两次 graph_template（2026-12-04 删掉 drug_producer）
    turn = ToolTurn(
        content="",
        calls=(
            ToolRequest(name="graph_template", args={"intent": "DISEASE_DRUG", "entity": "高血压"}, call_id="c1"),
            ToolRequest(name="graph_template", args={"intent": "DRUG_PRODUCER", "entity": "硝苯地平"}, call_id="c2"),
        ),
    )
    outcomes = {
        "graph_template": ToolOutcome(text="某制药厂", evidence=(GRAPH_EVIDENCE,)),
    }
    executor = AgentExecutor(ScriptedToolLLM([turn, ANSWER_TURN]), StubToolBox(outcomes))
    answer = executor.run(ctx())
    assert [call.tool for call in answer.trace] == ["graph_template", "graph_template"]
    # 同名同类型证据去重
    assert len(answer.evidence) == 1


def test_evidence_is_deduped_and_capped():
    outcomes = {
        "graph_template": ToolOutcome(text="x", evidence=(GRAPH_EVIDENCE, DOC_EVIDENCE)),
        "doc_search": ToolOutcome(text="y", evidence=(DOC_EVIDENCE,)),
    }
    turn = ToolTurn(
        content="",
        calls=(
            ToolRequest(name="graph_template", args={}, call_id="c1"),
            ToolRequest(name="doc_search", args={}, call_id="c2"),
        ),
    )
    executor = AgentExecutor(ScriptedToolLLM([turn, ANSWER_TURN]), StubToolBox(outcomes))
    answer = executor.run(ctx())
    assert len(answer.evidence) == 2


# --- 预算 ---


def test_step_budget_is_enforced():
    turns = [CALL_TURN for _ in range(10)]
    outcomes = {"graph_template": ToolOutcome(text="硝苯地平", evidence=(GRAPH_EVIDENCE,))}
    executor = AgentExecutor(ScriptedToolLLM(turns), StubToolBox(outcomes), max_steps=2)
    answer = executor.run(ctx())
    assert executor._llm.calls == 2
    assert any("步数上限" in note for note in answer.notes)
    # 没有最终正文时用「最后一次查到的事实」兜底，不再是证据标题列表
    assert answer.status is AnswerStatus.OK
    assert "硝苯地平" in answer.text
    assert "根据检索到的信息" not in answer.text
    assert answer.degraded is True


def test_last_turn_has_no_tools():
    """最后一轮不给工具：否则模型会把最后一轮也用来查，永远轮不到写正文。"""
    turns = [CALL_TURN for _ in range(10)]
    executor = make_executor(turns, max_steps=3)
    executor.run(ctx())
    assert executor._llm.tool_counts[:2] == [1, 1]
    assert executor._llm.tool_counts[-1] == 0


def test_last_turn_tool_calls_are_not_executed():
    """工具已经禁掉、模型还返回调用：不执行它，直接收尾，否则又没有正文。"""
    turns = [CALL_TURN, CALL_TURN, CALL_TURN]
    toolbox = StubToolBox({"graph_template": ToolOutcome(text="硝苯地平", evidence=(GRAPH_EVIDENCE,))})
    executor = AgentExecutor(ScriptedToolLLM(turns), toolbox, max_steps=2)
    answer = executor.run(ctx())
    # 第 1 轮执行了一次工具，第 2 轮（收尾轮）返回的调用被丢弃
    assert len(answer.trace) == 1
    assert "硝苯地平" in answer.text


def test_fallback_prefers_graph_facts_over_titles():
    """兜底只拿图谱工具的事实；文献摘录不参与拼正文。"""
    turns = [CALL_TURN, CALL_TURN]
    outcomes = {
        "graph_template": ToolOutcome(text="疾病-并发症：腹膜后淋巴结炎", evidence=(GRAPH_EVIDENCE,)),
        "doc_search": ToolOutcome(text="[1] 某指南 第2页：……", evidence=(DOC_EVIDENCE,)),
    }
    executor = AgentExecutor(ScriptedToolLLM(turns), StubToolBox(outcomes), max_steps=2)
    answer = executor.run(ctx())
    assert "腹膜后淋巴结炎" in answer.text
    assert "某指南" not in answer.text


def test_single_tool_failure_does_not_mark_degraded():
    """单次工具失败只是过程瑕疵：还有别的工具可用，trace 里也看得见，不算降级。"""
    outcomes = {"graph_template": ToolOutcome(text="工具调用失败", ok=False, note="boom")}
    answer = make_executor([CALL_TURN, ANSWER_TURN], outcomes).run(ctx())
    assert answer.status is AnswerStatus.OK
    assert answer.degraded is False
    assert any("工具调用失败" in note for note in answer.notes)


def test_tool_call_budget_is_enforced():
    turns = [
        ToolTurn(content="", calls=(ToolRequest(name="doc_search", args={}, call_id=f"c{i}"),))
        for i in range(10)
    ]
    executor = make_executor(turns, max_steps=10, max_tool_calls=2)
    answer = executor.run(ctx())
    assert len(answer.trace) == 2
    assert any("工具调用上限" in note for note in answer.notes)


def test_timeout_stops_loop():
    # 预算为 0 表示"一开始就超时"：循环必须先检查预算再调模型
    turns = [CALL_TURN for _ in range(10)]
    executor = make_executor(turns, max_steps=10, timeout_s=0.0)
    answer = executor.run(ctx())
    assert any("时间上限" in note for note in answer.notes)
    assert answer.trace == ()
    assert executor._llm.calls == 0
    # 用已有信息作答 = 降了一档
    assert answer.degraded is True


def test_remaining_budget_is_passed_to_model():
    """单次模型调用必须带上剩余预算，否则它能突破总时限。"""
    executor = make_executor([ANSWER_TURN], timeout_s=12.0)
    executor.run(ctx())
    passed = executor._llm.timeouts[0]
    assert passed is not None
    assert 0 < passed <= 12.0


def test_budget_exhausted_call_is_not_treated_as_llm_down():
    """调用超时若发生在预算耗尽时，应基于已有结果作答，而不是回退到 DAG。"""

    class SlowRaisingLLM(ScriptedToolLLM):
        def complete_with_tools(self, system, messages, tools, *, temperature=None, timeout_s=None):
            self.calls += 1
            self.timeouts.append(timeout_s)
            time.sleep(1.2)
            raise LLMUnavailableError("timeout")

    class ExplodingFallback:
        def run(self, ctx):  # pragma: no cover - 不该被调用
            raise AssertionError("fallback should not run when budget is the cause")

    executor = AgentExecutor(
        SlowRaisingLLM([]),
        StubToolBox(),
        fallback=ExplodingFallback(),
        max_steps=4,
        timeout_s=1.0,
    )
    answer = executor.run(ctx())
    assert any("超时" in note or "时间上限" in note for note in answer.notes)
    assert answer.status is AnswerStatus.INSUFFICIENT


def test_llm_down_still_falls_back_when_budget_remains():
    class ExplodingFallback:
        def __init__(self):
            self.calls = 0

        def run(self, ctx):
            self.calls += 1
            return Answer(text="回退答案", status=AnswerStatus.OK)

    fallback = ExplodingFallback()
    executor = AgentExecutor(
        ScriptedToolLLM([LLMUnavailableError("network down")]),
        StubToolBox(),
        fallback=fallback,
        timeout_s=30.0,
    )
    answer = executor.run(ctx())
    assert fallback.calls == 1
    assert answer.text == "回退答案"


# --- 失败与回退 ---


def test_failed_tool_is_recorded():
    outcomes = {"graph_template": ToolOutcome(text="错误：不可用", ok=False, note="graph_unavailable")}
    executor = AgentExecutor(ScriptedToolLLM([CALL_TURN, ANSWER_TURN]), StubToolBox(outcomes))
    answer = executor.run(ctx())
    assert answer.trace[0].ok is False
    assert answer.trace[0].note == "graph_unavailable"
    assert any("工具调用失败" in note for note in answer.notes)


def test_llm_failure_falls_back():
    class Fallback:
        def run(self, ctx):
            return Answer(
                text="回退答案",
                status=AnswerStatus.OK,
                route=Route.AGENT,
                evidence=(GRAPH_EVIDENCE,),
            )

    executor = AgentExecutor(
        ScriptedToolLLM([LLMUnavailableError("down")]),
        StubToolBox(),
        fallback=Fallback(),
    )
    answer = executor.run(ctx())
    assert answer.text == "回退答案"
    assert answer.mode == "agent"
    assert any("回退" in note for note in answer.notes)
    assert "agent" in answer.timings


def test_missing_llm_falls_back_immediately():
    class Fallback:
        def run(self, ctx):
            return Answer(text="回退答案", status=AnswerStatus.OK)

    executor = AgentExecutor(None, StubToolBox(), fallback=Fallback())
    answer = executor.run(ctx())
    assert answer.text == "回退答案"
    # 退回固定编排本身就是降级：答案不再来自模型自主规划
    assert answer.degraded is True


def test_no_llm_and_no_fallback_is_error():
    executor = AgentExecutor(None, StubToolBox(), fallback=None)
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.ERROR


def test_nothing_found_is_insufficient():
    executor = make_executor([ToolTurn(content="")], max_steps=1)
    answer = executor.run(ctx())
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.text == INSUFFICIENT_TEXT


def test_dag_fallback_wraps_agent_answer():
    from contexts.medical_qa.application.executor.agent_executor import DagFallback

    class StubAgent:
        def answer(self, question, classification):
            return Answer(text="DAG 答案", status=AnswerStatus.OK, evidence=(GRAPH_EVIDENCE,))

    class StubLinker:
        def link(self, text):
            return []

    class StubClassifier:
        def classify(self, question):
            from contexts.medical_qa.domain.intent.classifier import Classification
            from contexts.medical_qa.domain.intent.taxonomy import Intent

            return Classification(Intent.DISEASE_SYMPTOM, 0.9)

    executor = AgentExecutor(
        None,
        StubToolBox(),
        fallback=DagFallback(StubLinker(), StubClassifier(), StubAgent()),
    )
    answer = executor.run(ctx())
    assert answer.text == "DAG 答案"
    assert answer.mode == "agent"


# --- 图谱轨迹：agent 走没走图谱要能统计 ---


def test_graph_tool_path_is_recorded():
    outcomes = {"graph_template": ToolOutcome(text="硝苯地平", path="template")}
    answer = make_executor([CALL_TURN, ANSWER_TURN], outcomes).run(ctx())
    assert answer.graph_path == "template"
    assert answer.gate is None


def test_generated_path_wins_over_template():
    turn = ToolTurn(
        content="",
        calls=(
            ToolRequest(name="graph_template", args={"intent": "DISEASE_DRUG", "entity": "高血压"}, call_id="c1"),
            ToolRequest(name="nl2cypher", args={"question": "哪些药", "entity": "高血压"}, call_id="c2"),
        ),
    )
    outcomes = {
        "graph_template": ToolOutcome(text="硝苯地平", path="template"),
        "nl2cypher": ToolOutcome(text="图谱查询结果：氨氯地平", path="nl2cypher"),
    }
    answer = make_executor([turn, ANSWER_TURN], outcomes).run(ctx())
    assert answer.graph_path == "nl2cypher"


def test_no_graph_tool_means_none():
    answer = make_executor([ANSWER_TURN]).run(ctx())
    assert answer.graph_path == "none"
    assert answer.gate is None


def test_discarded_generated_result_is_recorded_as_gate():
    # 工具上报的 note 是 REASON_UNANCHORED（值 "unanchored"），对外契约叫 result_not_anchored
    outcomes = {
        "nl2cypher": ToolOutcome(
            text="查询结果没有挂在「高血压」上，判定为不可信，已丢弃。",
            ok=False,
            note="unanchored",
        )
    }
    turn = ToolTurn(
        content="",
        calls=(ToolRequest(name="nl2cypher", args={"question": "哪些药", "entity": "高血压"}, call_id="c1"),),
    )
    answer = make_executor([turn, ANSWER_TURN], outcomes).run(ctx())
    assert answer.gate == "result_not_anchored"
    assert answer.graph_path == "none"  # 结果被丢弃，不算走通图谱


# --- 检索过程不进正文（2026-12-04）---
#
# 实测「冠状病毒感染要吃什么药，它们都是哪些厂家生产的？」同一条问题跑两次：
# 一次 5 次工具、正文干净；另一次多调了一次 doc_search（返回空），模型把
# 「文献检索未返回相关资料，以上仅为图谱内容」写进了正文结尾。
# 提示词与组合层各管一道，这里断言的是这两个"约束还在"，不是模型行为。
# （模型行为要靠人连跑三次验收，写成断言会 flaky。）


def test_system_prompt_keeps_drug_and_producer_questions_on_graph():
    assert "DRUG_PRODUCER" in SYSTEM
    assert "不要为它们检索文献" in SYSTEM


def test_system_prompt_forbids_narrating_retrieval():
    assert "不叙述检索过程" in SYSTEM
    assert "文献检索未返回" in SYSTEM


def test_retrieval_narration_is_dropped_for_fact_question():
    text = "常用药有氯霉素片。文献检索未返回相关资料，以上仅为图谱内容。"
    out = _drop_retrieval_narration(text, "冠状病毒感染要吃什么药，它们都是哪些厂家生产的？")
    assert "文献检索未返回" not in out
    assert "仅为图谱内容" not in out
    assert "氯霉素片" in out


def test_retrieval_narration_is_kept_when_evidence_is_asked():
    # 问了依据，「没查到」本身就是答案的一部分，不能剥
    text = "常用药有氯霉素片。文献检索未返回相关资料，以上仅为图谱内容。"
    out = _drop_retrieval_narration(text, "冠状病毒感染要吃哪些药，有什么依据？")
    assert out == text


def test_retrieval_narration_inside_a_sentence_keeps_the_rest():
    text = "常用药有氯霉素片（文献检索未返回相关资料）。"
    out = _drop_retrieval_narration(text, "高血压有什么症状")
    assert "氯霉素片" in out
    assert "文献检索" not in out


def test_narration_only_answer_is_not_emptied():
    # 整段只有这句话时宁可原样返回，也不给一条空答案
    text = "文献检索未返回相关资料，以上仅为图谱内容。"
    assert _drop_retrieval_narration(text, "高血压有什么症状") == text


def test_agent_answer_drops_retrieval_narration():
    turn = ToolTurn(content="常用药有氯霉素片。文献检索未返回相关资料，以上仅为图谱内容。")
    answer = make_executor([turn]).run(ctx("冠状病毒感染要吃什么药，它们都是哪些厂家生产的？"))
    assert answer.status is AnswerStatus.OK
    assert "文献检索未返回" not in answer.text
    assert "氯霉素片" in answer.text


def test_answer_trailing_punctuation_is_tidied():
    """模型常把分句标点和句号叠在一起：「…遵医嘱，。」"""
    turn = ToolTurn(content="建议就医明确后遵医嘱，。")
    answer = make_executor([turn]).run(ctx("高血压有什么症状"))
    assert answer.text.endswith("。")
    assert "，。" not in answer.text


def test_tool_markup_is_stripped_from_answer():
    """模型把原生调用标记当正文吐出来时，协议碎片不能进答案。"""
    turn = ToolTurn(
        content='<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="doc_search">'
        '<｜｜DSML｜｜ parameter name="query">三七 冲服 每日用量</｜｜DSML｜｜ parameter>'
    )
    answer = make_executor([turn]).run(ctx("三七粉怎么吃"))
    assert "DSML" not in answer.text
    assert "invoke" not in answer.text
    assert "三七 冲服" not in answer.text
    assert answer.degraded is True
    assert any("工具调用片段" in note for note in answer.notes)


def test_markup_only_answer_is_retried_once():
    """正文被调用标记顶掉时补一次请求，用户不该为模型的抖动重问一遍。"""
    markup = '<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="doc_search">'
    turns = [ToolTurn(content=markup), ToolTurn(content="资料里没有黄连的功效记载。")]
    answer = make_executor(turns).run(ctx("黄连有什么功效"))
    assert "DSML" not in answer.text
    assert "没有黄连" in answer.text
    assert answer.degraded is False
    assert any("重试一次补出正文" in note for note in answer.notes)


def test_markup_twice_falls_back_to_plain_text():
    markup = '<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="doc_search">'
    turns = [ToolTurn(content=markup), ToolTurn(content=markup)]
    answer = make_executor(turns).run(ctx("黄连有什么功效"))
    assert "没能正常生成" in answer.text
    assert answer.degraded is True
    assert any("重试仍然返回工具调用标记" in note for note in answer.notes)


def test_markup_after_prose_keeps_the_prose():
    """标记之前的正文是有效内容，要留下。"""
    cleaned, leaked = _drop_tool_markup("黄连没有收录。补充：<｜｜DSML｜｜ invoke name=\"x\">")
    assert leaked is True
    assert cleaned == "黄连没有收录。补充："


def test_markup_free_text_is_untouched():
    text = "高血压的常见症状包括头晕、头痛。"
    assert _drop_tool_markup(text) == (text, False)
