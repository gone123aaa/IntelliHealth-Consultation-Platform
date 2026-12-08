"""agent 模式的执行器：模型自主决定调用哪些工具、按什么顺序。

职责：
- 跑一个受限的工具调用循环（步数 / 调用次数 / 总超时三重预算）。
- 把每轮工具调用记进 `trace`，与证据一起回填给响应。
- 模型不可用或不支持工具调用时，回退到 `agent.py` 的 LangGraph 确定性编排。

主要定义：
- 常量：SYSTEM / INSUFFICIENT_TEXT。
- 类：DagFallback（把 MultiHopAgent 适配成执行器）、AgentExecutor。

与 graph/hybrid 的唯一差别是「谁决定调用顺序」：这里由模型决定。
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import replace
from typing import Any, Sequence

from contexts.medical_qa.application.executor.base import ExecContext, LinkerLike
from contexts.medical_qa.application.tools import ToolBox
from contexts.medical_qa.domain.errors import DomainError, LLMUnavailableError
from contexts.medical_qa.domain.graph.gate import REASON_UNANCHORED
from contexts.medical_qa.domain.guardrail.boundary import DISCLAIMER
from contexts.medical_qa.domain.intent.classifier import DOCUMENT_HINT_PATTERN, IntentClassifier
from contexts.medical_qa.domain.model import (
    Answer,
    AnswerStatus,
    Evidence,
    Question,
    Route,
    ToolCall,
    ToolTurn,
)
from contexts.medical_qa.domain.ports import ToolCallingPort

logger = logging.getLogger(__name__)

SYSTEM = """你是大健康知识助手，可以调用工具查询知识图谱与文献资料。

工具选择规则（按问题类型判断，不要一律先查图谱）：
1. 医药结构化问题（有哪些症状／药品／检查／忌口／科室、某个药能治哪些病）→ 先用 graph_template；
2. 问「怎么治、怎么预防、为什么、有什么副作用、平时注意什么」→ 先用 doc_search 检索文献；
   「该吃什么药／用什么药／有哪些药／哪个厂家生产」是图谱里的结构化关系
   （DISEASE_DRUG / DRUG_PRODUCER），属于第 1 类与第 3 类，不要为它们检索文献；
3. 问厂家、生产商 → 用 graph_template，`intent` 填 `DRUG_PRODUCER`、`entity` 填药名；
   药名来自前一步的用药列表，一次一个药（这是「药品-厂商」这条关系的唯一入口）；
4. 预定义关系表达不了、但图谱能回答 → 用 nl2cypher，一次就够；
5. 工具回「实体不存在」「没通过校验」「结果未锚定」时，不要用同样的参数重试，改换工具或换名称；
6. 文献没检索到相关片段时，改用图谱或 nl2cypher 再试一次；
7. 同一个工具、同样的参数不要重复调用；列举名称时不要出现重复项；信息足够就停止调用；
8. 最多调用 10 次工具；
9. 一句话里含两个子问题（如「有什么并发症？要吃什么药？」）时，每个子问题最多查一次；
   信息足够就开始写正文，不要为了用满预算硬查——最后一轮没有工具可用，只能写正文；
10. 问「忌口 / 饮食不能吃什么」而候选病不止一个时，对**每个候选病各查一次** `DISEASE_NO_EAT`
    （预算内，按可能性排序取前几个），不要只查第一个；某个病没有数据就说该病没有，
    不要用「清淡饮食」这类通用建议顶替。

回答要求：
- 只写资料里有的内容，不编造，不做诊断或处方结论；
- 只写结论，不叙述检索过程：不要写「文献检索未返回」「未检索到相关文献」「以上仅为图谱内容」
  这类话；只有用户明确问依据、文献、指南时才提一句；
- **图谱工具查到的内容要如实写进正文**：即使看起来和问题关联不强，也不要自行删掉；
  确实关联有限时，保留它并在结尾加一句说明（如「以上为图谱收录的相关关系，可能与本次问题关联有限」）；
- 3-6 句、不超过 300 字，只输出正文，不要 Markdown。
"""

INSUFFICIENT_TEXT = (
    "未能从图谱或文献中获取有效信息，请换一种问法。"
    "本平台的资料是中文医学期刊文献（临床研究、指南解读与基础实验研究），"
    "不含药品说明书、中药方剂与药典资料。"
)

# 剩余预算低于这个值就不再发起模型调用：一次调用至少要留这么久才有意义
MIN_CALL_SECONDS = 1.0

# 这两个工具的结果是「事实清单」，兜底作答时可以直接拿出来用；
# doc_search 的结果是摘录片段，拼进正文会变成另一坨引用，不用它兜底。
_GRAPH_TOOLS = frozenset({"graph_template", "nl2cypher"})

# 兜底正文的长度上限：一句话够说明查到了什么，太长又变回「罗列」。
_FACT_LIMIT = 220

# 模型会把「文献没查到」写进正文（实测结尾是「文献检索未返回相关资料，以上仅为图谱内容」）。
# 用户没问依据时这是检索过程、不是答案，剥掉；问了依据时它是答案的一部分，保留。
# 匹配到句末标点为止：叙述基本是独立分句或句尾括号，不能只吃掉半句留下「返回相关资料」。
_NARRATION_PATTERN = re.compile(
    r"文献[^。！？；\n]{0,20}(未|没有|暂无|为空|未返回)[^。！？；\n]*"
    r"|(未能|没有|未)检索到[^。！？；\n]{0,10}文献[^。！？；\n]*"
    r"|检索不到[^。！？；\n]{0,10}文献[^。！？；\n]*"
    r"|(以上|以下)[^。！？；\n]{0,6}(仅|只)[^。！？；\n]{0,8}图谱[^。！？；\n]*"
    r"|仅(使用|依据|来自)[^。！？；\n]{0,8}图谱[^。！？；\n]*"
)

# 问句要依据时，「没查到」本身就是答案的一部分：此时不剥。
# 在分类器的文献线索之外，补「依据 / 证据 / 出处 / 来源」——它们同样是在要证据。
_WANTS_EVIDENCE = re.compile(DOCUMENT_HINT_PATTERN.pattern + r"|依据|证据|出处|来源|原文")

# 剥句用的句子边界：中文句末标点与换行，标点留在前一句末尾
_SENTENCE_END = re.compile(r"(?<=[。！？；\n])")


# 模型原生工具调用标记的分隔符。出现它就说明这一轮的工具调用没被解析，
# 标记和参数会被当成正文直接显示给用户（实测一次「三七粉怎么吃」就是这样）。
_TOOL_MARKUP = "｜｜DSML｜｜"

# 剥离标记后正文短于这个长度，就认为整段回答都是协议碎片
_MIN_PROSE = 8

_TOOL_MARKUP_FALLBACK = (
    "本次回答没能正常生成（工具调用片段未被正确解析），请重新提问，或换一种问法。"
)

# 剥掉标记后没剩正文时，补一次「只要正文」的请求，不再给工具
_MARKUP_NUDGE = (
    "上一轮你输出的是工具调用标记，不是回答。请直接给出最终回答正文："
    "不要再调用任何工具，也不要输出任何调用标记。"
)


def _drop_tool_markup(text: str) -> tuple[str, bool]:
    """剥掉混进正文的模型工具调用标记。

    模型有时把原生 tool-call 协议当成正文吐出来，形如
    `<｜｜DSML｜｜ invoke name="doc_search">…</｜｜DSML｜｜ parameter>`。
    这类片段对用户没有意义，且会连带把查询参数一起显示。只保留标记之前的正文，
    标记之后的内容整段丢弃（那里只会是协议碎片，不是答案）。

    Args:
        text: 模型给出的正文。

    Returns:
        (处理后的正文, 是否发现过标记)。正文可能被清空，由调用方决定兜底文案。
    """
    index = text.find(_TOOL_MARKUP)
    if index < 0:
        return text, False
    head = text[:index]
    snippet = head[: head.rfind("<")] if "<" in head else head
    cleaned = snippet.strip()
    return (cleaned if len(cleaned) >= _MIN_PROSE else ""), True


def _tidy_answer(text: str) -> str:
    """收一下模型常见的标点尾巴。

    实测「…需就医明确后遵医嘱，。」这种结尾：模型把分句标点和句号叠在一起。
    只处理正文末尾的标点，不动句子内容。

    Args:
        text: 模型给出的正文。

    Returns:
        去掉重复/悬空尾标点后的正文。
    """
    cleaned = re.sub(r"[，、；：,;:]+(?=。)", "", text)
    cleaned = re.sub(r"。{2,}", "。", cleaned)
    return cleaned.strip()


def _drop_retrieval_narration(text: str, question: str) -> str:
    """把「文献没查到」这类检索过程从正文里剥掉。

    提示词已经要求「只写结论、不叙述检索过程」，但模型不一定听话——同一条问题
    实测两次，其中一次就把叙述写进了正文结尾。组合层兜一道：用户没问依据时剥掉，
    问了依据时原样保留（那时「没查到」本身就是答案的一部分）。

    只删「这句话删完就只剩标点」的句子；一句话里夹带叙述的，删掉叙述留其余内容。
    剥完为空时返回原文，不给出空答案。

    Args:
        text: 模型给出的正文。
        question: 用户原句，用来判断是否问了依据。

    Returns:
        处理后的正文。
    """
    if _WANTS_EVIDENCE.search(question):
        return text
    sentences = [part for part in _SENTENCE_END.split(text) if part.strip()]
    kept: list[str] = []
    changed = False
    for part in sentences:
        if _NARRATION_PATTERN.search(part) is None:
            kept.append(part)
            continue
        changed = True
        residual = _NARRATION_PATTERN.sub("", part).strip()
        # 删完可能留下半截括号：一并清掉，别把「（」带进正文
        residual = residual.rstrip("（(）)、，,;；:： ")
        residual = re.sub(r"[（(]$", "", residual).strip()
        # 删完只剩标点/空白：整句丢弃；还剩实质内容：留下剩余部分
        if len(re.sub(r"[\s。！？；、，,;.（()）]", "", residual)) < 6:
            continue
        kept.append(residual)
    if not changed:
        return text
    return "".join(kept).strip() or text


def _shorten(text: str, limit: int = _FACT_LIMIT) -> str:
    """把工具结果压成一句能进正文的话。

    Args:
        text: 工具结果正文（多行、可能带编号）。
        limit: 最大字符数。

    Returns:
        单行文本；超长时在句末标点处截断，没有句末标点时直接截断并加省略号。
    """
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat.rstrip("。；; ")
    window = flat[:limit]
    cut = max(window.rfind(mark) for mark in ("。", "；", ";", "，", ","))
    return (window[:cut] if cut > 0 else window).rstrip("。；; ")


class DagFallback:
    """把 LangGraph 确定性编排适配成执行器。

    Attributes:
        _linker: 实体链接器。
        _classifier: 意图分类器。
        _agent: 多跳 Agent（`MultiHopAgent`）。
    """

    def __init__(self, linker: LinkerLike, classifier: IntentClassifier, agent) -> None:
        """装配回退链路。

        Args:
            linker: 实体链接器。
            classifier: 意图分类器。
            agent: 具备 `answer(question, classification)` 的编排器。
        """
        self._linker = linker
        self._classifier = classifier
        self._agent = agent

    def run(self, ctx: ExecContext) -> Answer:
        """执行确定性多跳编排。

        Args:
            ctx: 执行上下文。

        Returns:
            补齐模式标记的 Answer。
        """
        question = Question(original=ctx.text)
        question = question.with_entities(self._linker.link(question.normalized))
        classification = self._classifier.classify(question)
        answer = self._agent.answer(question, classification)
        return replace(answer, mode=ctx.mode.value)


class AgentExecutor:
    """工具调用执行器。

    Attributes:
        _llm: 支持工具调用的模型端口（可为 None）。
        _toolbox: 工具集合。
        _fallback: 回退执行器（可为 None）。
        _max_steps: 模型轮数上限。
        _max_tool_calls: 工具调用总次数上限。
        _timeout_s: 总超时秒数。
    """

    def __init__(
        self,
        llm: ToolCallingPort | None,
        toolbox: ToolBox,
        *,
        fallback: DagFallback | None = None,
        max_steps: int = 5,
        max_tool_calls: int = 10,
        timeout_s: float = 24.0,
    ) -> None:
        """装配执行器。

        Args:
            llm: 支持工具调用的模型端口，None 表示直接走回退。
            toolbox: 工具集合。
            fallback: 回退执行器。
            max_steps: 模型轮数上限。
            max_tool_calls: 工具调用总次数上限。
            timeout_s: 总超时秒数。
        """
        self._llm = llm
        self._toolbox = toolbox
        self._fallback = fallback
        self._max_steps = max(1, int(max_steps))
        self._max_tool_calls = max(1, int(max_tool_calls))
        self._timeout_s = max(0.0, float(timeout_s))

    def apply_overrides(self, *, timeout_s: float | None = None, max_steps: int | None = None) -> None:
        """在线更新运行参数（管理端配置热改）。

        这两个值在每次 `run()` 时读取，因此改完立即生效，不必重启。

        Args:
            timeout_s: 新的总超时秒数；None 表示不改。
            max_steps: 新的最大模型轮数；None 表示不改。
        """
        if timeout_s is not None:
            self._timeout_s = max(0.0, float(timeout_s))
        if max_steps is not None:
            self._max_steps = max(1, int(max_steps))

    # --- 对外 ---
    def run(self, ctx: ExecContext) -> Answer:
        """执行一次工具调用问答。

        Args:
            ctx: 执行上下文。

        Returns:
            带 trace 的 Answer。
        """
        started = time.perf_counter()
        notes: list[str] = []
        trace: list[ToolCall] = []
        evidence: list[Evidence] = []
        paths: list[str] = []
        cyphers: list[str] = []
        # 成功取到的图谱工具结果正文：预算/步数耗尽、模型又没写正文时，用它兜底作答，
        # 而不是把证据标题拼成「根据检索到的信息：A.pdf、B.pdf」。
        facts: list[str] = []

        # 翻页不经过模型：「再显示 5 种」= 上一轮语句换一页，直接查出来返回
        if ctx.page is not None and ctx.previous_cypher:
            paged = self._toolbox.page(
                ctx.page, cypher=ctx.previous_cypher, history=ctx.history
            )
            if paged is not None:
                return self._answer(
                    ctx,
                    paged.text,
                    paged.status,
                    timings={"agent": _ms(started)},
                    notes=[*notes, *paged.notes],
                    evidence=paged.evidence,
                    graph_path="template",
                    cypher=paged.cypher,
                )

        if self._llm is None or not getattr(self._llm, "available", False):
            return self._fallback_answer(ctx, notes + ["模型不可用，已回退到固定多跳编排"], started)

        # 上文按对话消息回填给模型：工具调用循环天然支持多轮，不用另拼提示词
        messages: list[dict[str, Any]] = [
            {"role": role, "content": text} for role, text in ctx.history[-6:]
        ]
        messages.append({"role": "user", "content": ctx.text})
        content = ""
        finished = False
        # 降级的三种情形：预算/步数耗尽、正文空用摘要代替、退回固定编排。
        # 单次工具调用失败不算——还有别的工具可用，且 trace 里看得见。
        degraded = False
        stopped_early = False

        for step in range(self._max_steps):
            remaining = self._remaining(started)
            if remaining <= MIN_CALL_SECONDS:
                notes.append("已达时间上限，基于已获取的信息作答")
                degraded = True
                stopped_early = True
                break
            # 最后一轮不给工具：否则模型会把最后一轮也用来查，永远轮不到写正文。
            # 实测「Brenneman综合征有什么并发症？要吃什么药？」4 轮全在调工具，
            # 结果是「已达步数上限 + 模型未给出正文」。
            final_turn = step == self._max_steps - 1
            try:
                turn = self._llm.complete_with_tools(
                    SYSTEM,
                    messages,
                    [] if final_turn else list(self._toolbox.specs()),
                    temperature=0.2,
                    timeout_s=remaining,
                )
            except LLMUnavailableError as exc:
                logger.warning("agent tool loop failed at step %d: %s", step, exc.detail)
                if self._remaining(started) <= MIN_CALL_SECONDS:
                    # 是预算耗尽导致的超时，不是模型不可用：用已有结果作答
                    notes.append("模型调用超时，基于已获取的信息作答")
                    degraded = True
                    stopped_early = True
                    break
                return self._fallback_answer(
                    ctx, notes + ["工具调用不可用，已回退到固定多跳编排"], started
                )

            if not turn.calls:
                content = turn.content
                finished = True
                break

            if final_turn:
                # 工具已经禁掉了它还返回调用：不执行（执行就又没有正文），直接收尾
                content = turn.content or ""
                finished = bool(content.strip())
                break

            messages.extend(
                self._tool_messages(ctx, turn, trace, evidence, notes, paths, cyphers, facts)
            )

        if not finished:
            degraded = True
            # 预算耗尽时已经说明过原因，不要再补一句「步数上限」自相矛盾
            if not stopped_early:
                notes.append("已达步数上限，基于已获取的信息作答")

        elapsed = _ms(started)
        graph_path, gate = _graph_trace(paths, trace)
        if not content.strip():
            # 兜底用「已经查到的事实」，不用证据标题：标题拼出来的是一串文件名，
            # 既不是答案，还会把 `_NormalPdf` 这种抓取痕迹带进正文。
            if facts:
                content = (
                    f"已查到：{_shorten(facts[-1])}。"
                    "本次没能在预算内查完全部子问题，以上只覆盖其中一部分。"
                )
                notes.append("模型未给出正文，已改用最后一次查到的结果作答")
                degraded = True
            else:
                titles = [item.title for item in evidence]
                if titles:
                    content = f"检索到 {len(titles)} 条资料，但没能在预算内整理成回答，请点开依据自行核对。"
                    notes.append("模型未给出正文，已用检索结果说明代替")
                    degraded = True
                else:
                    return self._answer(
                        ctx,
                        INSUFFICIENT_TEXT,
                        AnswerStatus.INSUFFICIENT,
                        timings={"agent": elapsed},
                        notes=notes,
                        trace=trace,
                        graph_path=graph_path,
                        gate=gate,
                        degraded=degraded,
                        cypher=cyphers[-1] if cyphers else None,
                    )

        if any(not call.ok for call in trace):
            notes.append(f"有 {sum(1 for call in trace if not call.ok)} 次工具调用失败")

        # 模型偶尔把原生工具调用标记当正文吐出来：协议碎片绝不能进答案
        content, leaked = _drop_tool_markup(content)
        if leaked:
            notes.append("模型返回了未解析的工具调用片段，已剥离")
            if not content.strip():
                content = self._retry_plain_text(ctx, messages, notes, started)
            if not content.strip():
                content = _TOOL_MARKUP_FALLBACK
                degraded = True

        return self._answer(
            ctx,
            _tidy_answer(_drop_retrieval_narration(content.strip(), ctx.text)),
            AnswerStatus.OK,
            timings={"agent": elapsed},
            notes=notes,
            evidence=tuple(_dedupe(evidence)),
            trace=trace,
            graph_path=graph_path,
            gate=gate,
            degraded=degraded,
            cypher=cyphers[-1] if cyphers else None,
        )

    # --- 内部 ---
    def _retry_plain_text(
        self,
        ctx: ExecContext,
        messages: list[dict[str, Any]],
        notes: list[str],
        started: float,
    ) -> str:
        """正文被工具调用标记顶掉时，补一次「只要正文」的请求。

        泄漏是随机的（实测约五次一次），直接让用户重问是把自己的抖动成本转给用户。
        重试时不再给工具，并把上一轮的问题点明；仍拿不到正文才落到兜底文案。

        Args:
            ctx: 执行上下文，仅用于日志。
            messages: 本轮的对话消息。
            notes: 说明列表（就地追加）。
            started: 本次执行开始时间，用来算剩余预算。

        Returns:
            重试得到的正文；仍拿不到时返回空串。
        """
        remaining = self._remaining(started)
        if remaining <= MIN_CALL_SECONDS:
            return ""
        try:
            turn = self._llm.complete_with_tools(
                SYSTEM,
                [*messages, {"role": "user", "content": _MARKUP_NUDGE}],
                [],
                temperature=0.2,
                timeout_s=remaining,
            )
        except LLMUnavailableError as exc:
            logger.warning("plain-text retry failed for %r: %s", ctx.text[:40], exc.detail)
            return ""
        text, leaked_again = _drop_tool_markup(turn.content or "")
        if leaked_again:
            notes.append("重试仍然返回工具调用标记")
            return ""
        if text.strip():
            notes.append("模型返回的是工具调用标记，已重试一次补出正文")
        return text

    def _remaining(self, started: float) -> float:
        """返回本次执行剩余的时间预算。

        Args:
            started: perf_counter 起点。

        Returns:
            剩余秒数，可能为负。
        """
        return self._timeout_s - (time.perf_counter() - started)

    def _tool_messages(
        self,
        ctx: ExecContext,
        turn: ToolTurn,
        trace: list[ToolCall],
        evidence: list[Evidence],
        notes: list[str],
        paths: list[str],
        cyphers: list[str],
        facts: list[str],
    ) -> list[dict[str, Any]]:
        """执行本轮工具调用并构造回填给模型的消息。

        Args:
            ctx: 执行上下文。
            turn: 本轮模型输出。
            trace: 累积的调用轨迹。
            evidence: 累积的证据。
            notes: 累积的说明。
            paths: 累积的图谱路径（template / nl2cypher），用于写 graph_path。
            cyphers: 累积的图谱语句，最后一条写进 meta.cypher 供下一轮翻页复用。
            facts: 成功的图谱工具结果正文，兜底作答时用最后一条。

        Returns:
            追加到对话历史的消息列表（assistant + 若干 tool）。
        """
        calls_payload: list[dict[str, Any]] = []
        results: list[tuple[str, str]] = []

        for index, request in enumerate(turn.calls):
            call_id = request.call_id or f"call_{len(trace)}_{index}"
            if len(trace) >= self._max_tool_calls:
                text = "已达工具调用上限，请基于已有信息作答。"
                note = "budget_exhausted"
                ok = False
                notes.append("已达工具调用上限")
            else:
                started = time.perf_counter()
                outcome = self._toolbox.call(request.name, request.args)
                ok = outcome.ok
                text = outcome.text
                note = outcome.note
                if outcome.path:
                    paths.append(outcome.path)
                if outcome.cypher:
                    cyphers.append(outcome.cypher)
                if ok and text.strip() and request.name in _GRAPH_TOOLS:
                    facts.append(text)
                trace.append(
                    ToolCall(
                        tool=request.name,
                        args=dict(request.args),
                        ms=_ms(started),
                        ok=ok,
                        note=note,
                    )
                )
                evidence.extend(outcome.evidence)

            calls_payload.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": request.name,
                        "arguments": json.dumps(dict(request.args), ensure_ascii=False),
                    },
                }
            )
            results.append((call_id, text))

        messages: list[dict[str, Any]] = [
            {"role": "assistant", "content": turn.content or "", "tool_calls": calls_payload}
        ]
        messages.extend(
            {"role": "tool", "tool_call_id": call_id, "content": text}
            for call_id, text in results
        )
        return messages

    def _fallback_answer(self, ctx: ExecContext, notes: list[str], started: float) -> Answer:
        """走回退链路；没有回退时返回明确错误。

        Args:
            ctx: 执行上下文。
            notes: 说明。
            started: 计时起点。

        Returns:
            回退产物或错误 Answer。
        """
        if self._fallback is None:
            return self._answer(
                ctx,
                "工具调用不可用，且没有可用的回退编排。",
                AnswerStatus.ERROR,
                timings={"agent": _ms(started)},
                notes=notes,
                degraded=True,
            )
        try:
            answer = self._fallback.run(ctx)
        except DomainError as exc:
            return self._answer(
                ctx,
                exc.user_message,
                AnswerStatus.ERROR,
                timings={"agent": _ms(started)},
                notes=notes + [exc.code],
                degraded=True,
            )
        # 退回固定编排本身就是降级：答案来自确定性跳序，不再是模型自主规划
        return replace(
            answer,
            mode=ctx.mode.value,
            timings={"agent": _ms(started), **dict(answer.timings)},
            notes=tuple(dict.fromkeys([*answer.notes, *notes])),
            degraded=True,
        )

    def _answer(
        self,
        ctx: ExecContext,
        text: str,
        status: AnswerStatus,
        *,
        timings: dict[str, int],
        notes: list[str],
        evidence: tuple[Evidence, ...] = (),
        trace: list[ToolCall] | None = None,
        graph_path: str = "none",
        gate: str | None = None,
        degraded: bool = False,
        cypher: str | None = None,
    ) -> Answer:
        """构造工具调用模式的 Answer。

        Args:
            ctx: 执行上下文。
            text: 正文。
            status: 状态。
            timings: 耗时。
            notes: 说明。
            evidence: 证据。
            trace: 调用轨迹。
            graph_path: 本次调用过的图谱路径（template / nl2cypher / page / none）。
            gate: 生成结果被锚定校验丢弃时的原因，其余情况为空。
            degraded: 是否降级（预算/步数耗尽、正文空用摘要代替、退回固定编排）。
            cypher: 本轮实际执行过的最后一条图谱语句，供下一轮翻页复用。

        Returns:
            填好公共字段的 Answer。
        """
        return Answer(
            text=text,
            status=status,
            route=Route.AGENT,
            evidence=evidence,
            disclaimer=DISCLAIMER,
            mode=ctx.mode.value,
            degraded=degraded,
            timings=dict(timings),
            notes=tuple(dict.fromkeys(note for note in notes if note)),
            trace=tuple(trace or ()),
            graph_path=graph_path,
            gate=gate,
            cypher=cypher,
        )


def _graph_trace(paths: Sequence[str], trace: Sequence[ToolCall]) -> tuple[str, str | None]:
    """从工具调用里还原「走没走图谱」，供管理端统计。

    生成式优先：只要成功取到过生成结果就记 nl2cypher（统计上最需要看的量）；
    否则成功用过模板就记 template；都没用上记 none。

    Args:
        paths: 每次工具调用上报的图谱路径。
        trace: 调用轨迹。

    Returns:
        (graph_path, gate)；gate 仅在生成结果被锚定校验丢弃时非空。
    """
    if "nl2cypher" in paths:
        graph_path = "nl2cypher"
    elif "template" in paths:
        graph_path = "template"
    else:
        graph_path = "none"
    # 工具上报的是 REASON_UNANCHORED（值 "unanchored"），契约里对外叫 result_not_anchored。
    # 之前这里直接比 "result_not_anchored"，全仓库没人产生这个字符串，gate 永远是 None。
    gate = (
        "result_not_anchored"
        if any(call.note == REASON_UNANCHORED for call in trace)
        else None
    )
    return graph_path, gate


def _dedupe(items: list[Evidence], limit: int = 6) -> list[Evidence]:
    """按 (kind, title) 去重并截断证据。

    Args:
        items: 证据列表。
        limit: 最多保留条数。

    Returns:
        去重后的证据列表。
    """
    seen: set[tuple[str, str]] = set()
    unique: list[Evidence] = []
    for item in items:
        key = (item.kind.value, item.title)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= limit:
            break
    return unique


def _ms(started: float) -> int:
    """计算自 started 起经过的毫秒数。

    Args:
        started: perf_counter 起点。

    Returns:
        非负毫秒数。
    """
    return int((time.perf_counter() - started) * 1000)
