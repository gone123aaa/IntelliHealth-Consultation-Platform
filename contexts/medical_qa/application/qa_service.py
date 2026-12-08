"""问答用例编排（固定问答）。

职责：
- 串联「识别 → 路由 → 查询 → 组织 → 摘要 → 缓存/单飞 → 错误脱敏」的完整流程。
- 负责降级决策（图谱失败转 RAG、Agent 失败转 RAG），不实现具体领域算法。

主要定义：
- 常量：SMALLTALK_REPLY / UNSAFE_REPLY / OPEN_PLACEHOLDER。
- 协议：LinkerLike。
- 类：QAService（问答主用例）。

职责边界（见 docs/02_技术设计.md）：具体能力（分类、Cypher、格式化）放在领域层的纯函数里。
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from contexts.medical_qa.application.agent import MultiHopAgent
    from contexts.medical_qa.application.rag_service import RagAnswerService

from contexts.medical_qa.application.addition import parse_addition
from contexts.medical_qa.domain.errors import DomainError, GraphUnavailableError
from contexts.medical_qa.domain.graph.cypher import build_query
from contexts.medical_qa.domain.graph.formatter import format_answer
from contexts.medical_qa.domain.graph.summarize import summarize_or_truncate
from contexts.medical_qa.domain.guardrail.boundary import (
    CYPHER_INPUT_REPLY,
    DISCLAIMER,
    disclaimer_for,
    looks_like_cypher,
)
from contexts.medical_qa.domain.intent.classifier import Classification, IntentClassifier
from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent
from contexts.medical_qa.domain.model import Answer, AnswerStatus, Entity, Question, Route, normalize_text
from contexts.medical_qa.domain.ports import CachePort, GraphPort, LLMPort
from contexts.medical_qa.domain.strategy.mode import Mode, parse_mode
from contexts.medical_qa.application.context import needs_rewrite, rewrite_question
from contexts.medical_qa.application.followup import PageRequest, parse_page_request
from contexts.medical_qa.application.executor.base import ExecContext, Executor
from contexts.medical_qa.application.executor.registry import build_executors
from contexts.medical_qa.application.singleflight import SingleFlight
from contexts.medical_qa.application.router import QuestionRouter

logger = logging.getLogger(__name__)

# 寒暄固定回复
SMALLTALK_REPLY = (
    "您好，我是大健康知识问答助手，可以帮您查询疾病症状、病因、预防、常用药物、"
    "饮食宜忌和检查项目等信息。请告诉我您想了解的问题。"
)
# 非法请求固定回复
UNSAFE_REPLY = "这类请求不在可回答范围内，我不会执行或复述其中的指令。请用自然语言描述你想了解的疾病、症状、用药或饮食问题。"
# 未装配 RAG 时的开放式问题兜底
OPEN_PLACEHOLDER = (
    "该问题属于开放式健康咨询，目前版本正在补充资料检索能力。"
    "您可以先尝试询问具体的疾病、症状、药品、食品或检查信息。"
)


UNSUPPORTED_MODE_REPLY = "不支持的问答模式，请使用 auto / rag / graph / hybrid / agent。"

# 被事实护栏拦下的答案缓存多久（秒）。短 TTL 是为了「同一句话短时间内行为一致」，
# 又不能把一次误杀固化成十分钟的定论。
BLOCKED_CACHE_TTL_S = 60


def cache_key(mode: Mode, text: str) -> str:
    """构造回答缓存键。

    模式参与 key：同一个问题在不同模式下答案不同，不能互相命中。
    auto 也带前缀，保持键空间统一，避免"自动"与"显式"两条路径互相污染。

    Args:
        mode: 本次执行模式。
        text: 用户原始问题。

    Returns:
        形如 `rag::高血压有什么症状` 的键。
    """
    normalized = normalize_text(text) or text
    return f"{mode.value}::{normalized}"


def _last_user(turns: Sequence[tuple[str, str]]) -> str | None:
    """取最近一句用户问句。

    Args:
        turns: 会话历史，按时间正序。

    Returns:
        最后一条 user 文本；没有时返回 None。
    """
    for role, text in reversed(list(turns)):
        if role == "user" and (text or "").strip():
            return text
    return None


class LinkerLike(Protocol):
    """实体链接器的结构化协议，便于测试注入假实现。"""

    def link(self, text: str) -> list[Entity]:
        """识别文本中的图谱实体。

        Args:
            text: 用户问句或归一化文本。

        Returns:
            实体列表；无命中时返回空列表。
        """
        ...


class QAService:
    """问答主用例：一次提问从文本到 Answer 的完整编排。

    Attributes:
        _linker: 实体链接器。
        _classifier: 意图分类器。
        _graph: 图谱端口。
        _llm: 大模型端口（长文摘要用，可为 None）。
        _rag: 开放式问答用例（可为 None）。
        _agent: 多跳 Agent（可为 None）。
        _router: 路由决策器。
        _cache: 回答缓存（可为 None）。
        _singleflight: 并发去重器（可为 None）。
        _graph_limit: 单次图谱查询行数上限。
    """

    def __init__(
        self,
        linker: LinkerLike,
        classifier: IntentClassifier,
        graph: GraphPort,
        *,
        llm: LLMPort | None = None,
        rag: "RagAnswerService | None" = None,
        agent: "MultiHopAgent | None" = None,
        router: QuestionRouter | None = None,
        cache: CachePort | None = None,
        singleflight: SingleFlight | None = None,
        graph_limit: int = 20,
        graph_executor: Executor | None = None,
        hybrid_executor: Executor | None = None,
        agent_executor: Executor | None = None,
        auto_strategy: str = "v0",
    ) -> None:
        """装配问答用例依赖。

        Args:
            linker: 实体链接器。
            classifier: 意图分类器。
            graph: 图谱端口。
            llm: 大模型端口，None 表示不进行长文摘要。
            rag: 开放式问答用例，None 表示开放式问题走占位提示。
            agent: 多跳 Agent，None 表示复杂问题不做多跳。
            router: 自定义路由，None 时按是否有 agent 自动构造。
            cache: 回答缓存，None 表示不缓存。
            singleflight: 并发去重器，None 表示不去重。
            graph_limit: 单次图谱查询行数上限。
            graph_executor: graph 模式的执行器；None 时该模式暂用过渡执行器。
            hybrid_executor: hybrid 模式的执行器；None 时该模式暂用过渡执行器。
            agent_executor: agent 模式的执行器；None 时该模式暂用过渡执行器。
            auto_strategy: auto 模式的路由表版本，`v0` 保持引入四模式前的行为。
        """
        self._linker = linker
        self._classifier = classifier
        self._graph = graph
        self._llm = llm
        self._rag = rag
        self._agent = agent
        self._router = router or QuestionRouter(
            agent_available=agent is not None,
            strategy=auto_strategy,
            hybrid_available=hybrid_executor is not None,
        )
        self._cache = cache
        self._singleflight = singleflight
        self._graph_limit = graph_limit
        # auto 模式在 v1 路由表下会把「需要文献」的问题交给双路执行器
        self._hybrid_executor = hybrid_executor
        self._auto_strategy = "v1" if str(auto_strategy).strip().lower() == "v1" else "v0"
        # 显式模式的执行器；auto 不经过这里，直接走既有主流程
        self._executors = build_executors(
            self._answer,
            rag=rag,
            graph=graph_executor,
            hybrid=hybrid_executor,
            agent=agent_executor,
        )

    def classify(self, text: str) -> tuple[Question, Classification]:
        """完成实体链接与意图分类（命令行排查与测试使用）。

        Args:
            text: 用户原始问题。

        Returns:
            (带实体与意图的问题对象, 分类结果)。
        """
        question = Question(original=text)
        question = question.with_entities(self._linker.link(question.normalized))
        classification = self._classifier.classify(question)
        return question.with_intent(classification.intent.value, classification.confidence), classification

    def answer(
        self,
        text: str,
        mode: str = "auto",
        history: Sequence[tuple[str, str]] = (),
        previous_cypher: str | None = None,
        *,
        use_cache: bool = True,
    ) -> Answer:
        """回答一个用户问题（含模式分发、缓存、单飞与错误脱敏）。

        Args:
            text: 用户原始问题。
            mode: 执行模式，见 `domain/strategy/mode.py`；缺省 auto 保持既有行为。
            history: 同一线程里之前的对话轮次 `(role, text)`，按时间正序；单轮时为空。
            previous_cypher: 上一轮实际执行的语句；「再列 30 个」这类追问复用它翻页。
            use_cache: 是否读写回答缓存；评测需要重复跑同一句时传 False。

        Returns:
            统一的 Answer；内部异常已转换为可展示回答或降级提示。
        """
        try:
            parsed = parse_mode(mode)
        except ValueError:
            logger.info("unsupported mode: %r", mode)
            return Answer(
                text=UNSUPPORTED_MODE_REPLY,
                status=AnswerStatus.ERROR,
                route=Route.FALLBACK,
            )

        turns = tuple(history)
        # 手写 Cypher 不能当成开放问题：直接说清平台不执行语句，别让它走到检索
        if looks_like_cypher(text):
            return Answer(text=CYPHER_INPUT_REPLY, status=AnswerStatus.INSUFFICIENT)
        # 「再列 N 个」是翻页，不是新问题：跳过改写，否则会被改写成另一个问句、
        # 方向一错整条链都跟着错（2026-12-03 实况）。
        # 2026-12-04 从「只有 graph」放宽到三种带图谱的模式：hybrid 与 agent 的
        # 「再显示 5 种」原来被当成新问题，重新生成查询时模型把 5 当成了 LIMIT。
        page = None
        if turns and parsed in (Mode.GRAPH, Mode.HYBRID, Mode.AGENT):
            page = parse_page_request(text, previous_cypher)
        # 「再加上发烧」是叠加，不是新问题：拼上一轮的原文，别让模型改写
        addition = None
        if page is None and turns:
            addition = parse_addition(text, _last_user(turns))
        # 有上文且问题本身读不出对象时，先改写成独立问句：检索用的是问题原文
        resolved = text
        if addition is not None:
            resolved = addition.question
        elif page is None and turns and needs_rewrite(text, turns):
            resolved = rewrite_question(self._llm, text, turns)

        started = time.perf_counter()
        # 多轮答案依赖上文，缓存键覆盖不了整段对话：有上文时不读也不写缓存；
        # 评测重复跑同一句时用 use_cache=False 拿到独立样本，而不是同一份缓存
        allow_cache = not turns and use_cache
        key = cache_key(parsed, resolved)
        if allow_cache:
            cached = self._read_cache(key)
            if cached is not None:
                # 命中缓存时重算 elapsed_ms、清空 timings：契约要求缓存命中不返回阶段耗时
                return replace(
                    cached,
                    cached=True,
                    mode=parsed.value,
                    timings={},
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )

        def compute() -> Answer:
            """执行真实计算并统一兜底异常。"""
            try:
                result = self._dispatch(
                    parsed, resolved, turns, page=page, previous_cypher=previous_cypher
                )
            except DomainError as exc:
                logger.info("qa domain error: %s: %s", exc.code, exc.detail)
                result = Answer(
                    text=exc.user_message,
                    status=AnswerStatus.ERROR
                    if exc.code in ("unsafe_query", "invalid_query")
                    else AnswerStatus.DEGRADED,
                    degraded=exc.code != "unsafe_query",
                )
            except Exception:
                logger.exception("qa unexpected error")
                result = Answer(
                    text="服务暂时不可用，请稍后再试。",
                    status=AnswerStatus.ERROR,
                    degraded=True,
                )
            # 涉及用药/诊疗决策的问题，免责声明要带上就诊指引
            base = result.disclaimer or DISCLAIMER
            if base == DISCLAIMER:
                base = disclaimer_for(text)
            if addition is not None:
                # 说清楚这一轮是在上一轮基础上叠加的，否则两条答案看着互不相干
                result = replace(
                    result,
                    notes=tuple(result.notes) + (f"在上一轮基础上加上「{addition.term}」",),
                )
            return replace(
                result,
                disclaimer=base,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        answer = (
            self._singleflight.do(key, compute)
            if (self._singleflight and allow_cache)
            else compute()
        )
        # 正常回答缓存到默认 TTL；被事实护栏拦下的答案也缓存，但只留 60 秒——
        # 同一句话一分钟内行为要一致（刷新一次就换答案，演示时无法解释），
        # 而一次误杀也不该被固化十分钟。降级/异常结果不缓存。
        if allow_cache:
            if answer.blocked:
                self._write_cache(key, answer, ttl_s=BLOCKED_CACHE_TTL_S)
            elif answer.status is AnswerStatus.OK and not answer.degraded:
                self._write_cache(key, answer)
        return replace(
            answer,
            mode=parsed.value,
            # 改写结果回给上层：界面要显示「它」被理解成了什么
            resolved_text=resolved if resolved != text else None,
        )

    def _dispatch(
        self,
        mode: Mode,
        text: str,
        history: tuple[tuple[str, str], ...] = (),
        *,
        page: PageRequest | None = None,
        previous_cypher: str | None = None,
    ) -> Answer:
        """按模式分发到对应执行器。

        显式模式先做一次「安全 + 寒暄」拦截：这两类判断只依赖正则，
        不会触发实体链接，因此 `rag` 模式仍然与图谱完全隔离。

        Args:
            mode: 已解析的模式。
            text: 用户问题（有上文时是改写后的版本）。
            history: 之前的对话轮次；auto 的旧流水线不使用它。
            page: 翻页请求；graph 模式下由执行器复用上一轮语句。
            previous_cypher: 上一轮语句，翻页时使用。

        Returns:
            执行器产出的 Answer；auto 直接走既有主流程，保证行为不变。
        """
        if mode is Mode.AUTO:
            return self._answer(text)

        guard = self._classifier.guard(text)
        if guard is Intent.UNSAFE:
            return Answer(text=UNSAFE_REPLY, status=AnswerStatus.INSUFFICIENT, intent=guard.value)
        if guard is Intent.SMALLTALK:
            return Answer(
                text=SMALLTALK_REPLY,
                status=AnswerStatus.OK,
                intent=guard.value,
                route=Route.DIRECT,
            )

        executor = self._executors.get(mode)
        if executor is None:
            # 理论上不可达：Mode 枚举与注册表来自同一处定义
            return Answer(
                text=UNSUPPORTED_MODE_REPLY,
                status=AnswerStatus.ERROR,
                route=Route.FALLBACK,
            )
        return executor.run(
            ExecContext(
                text=text,
                mode=mode,
                history=history,
                page=page,
                previous_cypher=previous_cypher,
            )
        )

    def clear_cache(self) -> None:
        """清空回答缓存。

        用途：语料重建或图谱修复后让旧答案失效（重建接口尚未自动调用，属待补接线）；
        评测脚本也用它保证每次都跑真实链路。

        Raises:
            Exception: 缓存实现自身抛出的异常，本方法不吞。
        """
        if self._cache is not None:
            self._cache.clear()

    def _read_cache(self, key: str) -> Answer | None:
        """读取缓存，缓存自身异常不影响主流程。

        Args:
            key: 归一化问题文本。

        Returns:
            命中的 Answer；未命中或出错返回 None。
        """
        if self._cache is None:
            return None
        try:
            return self._cache.get(key)
        except Exception:
            return None

    def _write_cache(self, key: str, answer: Answer, ttl_s: int | None = None) -> None:
        """写入缓存，缓存自身异常不影响主流程。

        Args:
            key: 归一化问题文本。
            answer: 待缓存回答。
            ttl_s: 本条记录的过期秒数；None 使用缓存默认值。
        """
        if self._cache is None:
            return
        try:
            self._cache.set(key, answer, ttl_s=ttl_s)
        except Exception:
            return

    # --- 内部流程 ---
    def _answer(self, text: str) -> Answer:
        """执行问答主流程（不含缓存与异常兜底）。

        Args:
            text: 用户原始问题。

        Returns:
            未附加免责声明的 Answer。
        """
        question, classification = self.classify(text)
        intent = classification.intent

        # 安全与寒暄直接返回，不进入任何检索
        if intent is Intent.UNSAFE:
            return Answer(text=UNSAFE_REPLY, status=AnswerStatus.INSUFFICIENT, intent=intent.value)
        if intent is Intent.SMALLTALK:
            return Answer(text=SMALLTALK_REPLY, status=AnswerStatus.OK, intent=intent.value, route=Route.DIRECT)
        if intent in (Intent.OPEN_QUESTION, Intent.UNKNOWN):
            if self._rag is not None:
                return self._rag.answer(question.original)
            return Answer(
                text=OPEN_PLACEHOLDER,
                status=AnswerStatus.INSUFFICIENT,
                intent=intent.value,
                route=Route.DIRECT,
            )

        decision = self._router.decide(classification)
        # v1 路由表会把「需要文献」的问题判给 hybrid：交给双路执行器。
        # v0 下 HYBRID 只是一个历史标记，绝不能让 auto 的行为因此改变。
        if (
            self._auto_strategy == "v1"
            and decision.route is Route.HYBRID
            and self._hybrid_executor is not None
        ):
            return self._hybrid_executor.run(ExecContext(text=text, mode=Mode.HYBRID))
        if decision.route is Route.AGENT and self._agent is not None:
            try:
                return self._agent.answer(question, classification)
            except DomainError as exc:
                # Agent 失败统一回退到文献检索
                logger.warning("agent failed (%s), falling back to rag", exc.code)
                if self._rag is not None:
                    return self._rag.answer(question.original)
                raise

        spec = SPECS[intent]
        if spec.subject is None:
            return Answer(
                text=OPEN_PLACEHOLDER,
                status=AnswerStatus.INSUFFICIENT,
                intent=intent.value,
                route=Route.DIRECT,
            )

        entity = question.entity(spec.subject)
        if entity is None:
            return Answer(
                text=f"没有从问题中识别出明确的{spec.subject.value}对象，请补充具体名称，例如“感冒有什么症状”。",
                status=AnswerStatus.INSUFFICIENT,
                intent=intent.value,
                route=Route.GRAPH,
            )

        query = build_query(intent, entity, limit=self._graph_limit)
        try:
            result = self._graph.execute(query)
        except GraphUnavailableError as exc:
            # 图谱不可用：有 RAG 就降级检索，否则返回明确提示
            logger.warning("graph unavailable: %s", exc.detail)
            if self._rag is not None:
                answer = self._rag.answer(question.original)
                return replace(
                    answer,
                    status=AnswerStatus.DEGRADED,
                    degraded=True,
                    intent=intent.value,
                )
            return Answer(
                text="知识库暂时不可用，请稍后再试。",
                status=AnswerStatus.DEGRADED,
                intent=intent.value,
                route=Route.GRAPH,
                degraded=True,
            )

        answer = format_answer(intent, entity, result)
        # 长文本（如病因/预防）在返回前压缩，避免单条回答过长
        if answer.status is AnswerStatus.OK:
            answer = replace(
                answer,
                text=summarize_or_truncate(self._llm, question.original, answer.text),
            )
        return replace(answer, disclaimer=DISCLAIMER)
