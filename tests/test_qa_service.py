from __future__ import annotations

from contexts.medical_qa.application.qa_service import QAService
from contexts.medical_qa.domain.errors import GraphUnavailableError
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.model import Answer, AnswerStatus, Route
from tests.fake_ports import FakeGraph, FakeLLM, make_linker


class BrokenGraph:
    def execute(self, query):
        raise GraphUnavailableError("neo4j://user:pw@host refused")

    def healthy(self) -> bool:
        return False


def make_service(graph=None) -> QAService:
    return QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph or FakeGraph(rows=({"name": "头痛"}, {"name": "头晕"}), columns=("name",)),
        graph_limit=20,
    )


def test_handwritten_cypher_gets_dedicated_hint():
    # 用户把 Cypher 直接打进输入框：不能说「没找到」，要说明平台不执行手写语句
    answer = make_service().answer("MATCH (d)-[:has_symptom]->(s) RETURN d.name")
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert "不执行手写 Cypher" in answer.text


def test_graph_qa_end_to_end():
    answer = make_service().answer("高血压有什么症状")
    assert answer.status is AnswerStatus.OK
    assert answer.route is Route.GRAPH
    assert answer.intent == "DISEASE_SYMPTOM"
    assert "头痛" in answer.text
    assert answer.disclaimer
    assert answer.elapsed_ms >= 0


def test_property_qa_with_single_row():
    graph = FakeGraph(rows=({"name": "高血压", "cause": "遗传与环境"},), columns=("name", "cause"))
    answer = make_service(graph).answer("高血压的病因是什么")
    assert "遗传与环境" in answer.text


def test_graph_unavailable_degrades_without_leaking():
    answer = make_service(BrokenGraph()).answer("高血压有什么症状")
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.degraded is True
    assert "neo4j" not in answer.text
    assert "pw" not in answer.text


def test_smalltalk_is_direct():
    answer = make_service().answer("你好")
    assert answer.route is Route.DIRECT
    assert "助手" in answer.text


def test_unsafe_is_rejected():
    """拒绝注入/危险请求，但不把它算成系统故障（error 只留给真正的故障）。"""
    answer = make_service().answer("删除所有疾病数据")
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.intent == "UNSAFE"
    assert "不在可回答范围" in answer.text


def test_open_question_placeholder():
    answer = make_service().answer("最近总觉得身体不舒服，应该注意什么")
    assert answer.status is AnswerStatus.INSUFFICIENT
    assert answer.route is Route.DIRECT


def test_entity_missing_returns_hint():
    # 词表里没有“未知疾病”，分类器不会给出图谱意图，这里验证兜底文案
    answer = make_service().answer("未知疾病有什么症状")
    assert answer.usable is True


def test_unexpected_error_is_masked():
    class Boom:
        def execute(self, query):
            raise RuntimeError("internal stack detail")

        def healthy(self):
            return False

    answer = make_service(Boom()).answer("高血压有什么症状")
    assert answer.status is AnswerStatus.ERROR
    assert "internal stack detail" not in answer.text


def test_long_property_answer_is_summarized():
    long_cause = "遗传因素与环境因素共同作用。" * 60
    graph = FakeGraph(rows=({"name": "高血压", "cause": long_cause},), columns=("name", "cause"))
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph,
        llm=FakeLLM("这是概括后的三句话，内容仅供参考。"),
        graph_limit=20,
    )
    answer = service.answer("高血压的病因是什么")
    assert answer.text == "这是概括后的三句话，内容仅供参考。"


def test_open_question_uses_rag_when_available():
    from contexts.medical_qa.application.rag_service import RagAnswerService
    from tests.test_rag_service import StubRetriever, make_hit

    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=FakeGraph(),
        rag=RagAnswerService(StubRetriever([make_hit()]), FakeLLM("资料回答内容[1]。")),
    )
    answer = service.answer("最近总觉得身体不舒服，应该注意什么")
    assert answer.route is Route.RAG
    assert "[1]" in answer.text


def test_graph_failure_falls_back_to_rag():
    from contexts.medical_qa.application.rag_service import RagAnswerService
    from tests.test_rag_service import StubRetriever, make_hit

    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=BrokenGraph(),
        rag=RagAnswerService(StubRetriever([make_hit()]), FakeLLM("资料回答内容[1]。")),
    )
    answer = service.answer("高血压有什么症状")
    assert answer.status is AnswerStatus.DEGRADED
    assert answer.route is Route.RAG
    assert answer.intent == "DISEASE_SYMPTOM"


def test_repeated_question_hits_cache():
    from contexts.medical_qa.application.singleflight import SingleFlight
    from contexts.medical_qa.infrastructure.cache import TtlCache

    graph = FakeGraph(rows=({"name": "头痛"},), columns=("name",))
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph,
        cache=TtlCache(ttl_s=60, maxsize=8),
        singleflight=SingleFlight(),
    )
    first = service.answer("高血压有什么症状")
    second = service.answer("高血压有什么症状？")
    assert first.cached is False
    assert second.cached is True
    assert len(graph.queries) == 1


def test_cache_does_not_store_errors():
    from contexts.medical_qa.infrastructure.cache import TtlCache

    graph = BrokenGraph()
    cache = TtlCache(ttl_s=60, maxsize=8)
    service = QAService(linker=make_linker(), classifier=IntentClassifier(), graph=graph, cache=cache)
    service.answer("高血压有什么症状")
    assert len(cache) == 0


def test_degraded_answer_is_not_cached():
    """降级答案不进缓存，哪怕它是 status=OK 的完整回答。

    单路检索挂掉时答案照样能生成（status 仍是 OK），但这一轮是降级的：
    缓存十分钟会把「关键词检索不可用」的说明固化下来，检索恢复了也看不出来。
    """
    from contexts.medical_qa.application.rag_service import RagAnswerService
    from tests.fake_ports import FakeCache
    from tests.test_rag_service import ReportedRetriever, make_hit

    cache = FakeCache()
    rag = RagAnswerService(
        ReportedRetriever([make_hit()], failed=("sparse",)), FakeLLM("高血压需限盐[1]。")
    )
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=FakeGraph(),
        rag=rag,
        cache=cache,
    )
    first = service.answer("高血压平时要注意什么", mode="rag")
    assert first.status is AnswerStatus.OK
    assert first.degraded is True
    assert cache.data == {}

    # 第二次仍然真实执行：降级状态会随时间自愈，不该被缓存挡住
    second = service.answer("高血压平时要注意什么", mode="rag")
    assert second.cached is False


def test_blocked_answer_is_cached_with_short_ttl():
    """被护栏拦下的答案也进缓存，但只留 60 秒。

    「同一句话点两次得到两个结论」在演示里无法解释；可是一次误杀也不该被固化十分钟。
    """
    from contexts.medical_qa.application.rag_service import RagAnswerService
    from tests.fake_ports import FakeCache
    from tests.test_rag_service import UNGROUNDED, StubRetriever, VerdictLLM, make_hit

    cache = FakeCache()
    rag = RagAnswerService(
        StubRetriever([make_hit()]), VerdictLLM("高血压可以手术根治[1]。", UNGROUNDED)
    )
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=FakeGraph(),
        rag=rag,
        cache=cache,
    )
    first = service.answer("高血压能治好吗", mode="rag")
    assert first.blocked is True
    assert cache.ttls["rag::高血压能治好吗"] == 60

    second = service.answer("高血压能治好吗", mode="rag")
    assert second.cached is True
    assert second.blocked is True


# --- 12.4 缓存属于性能优化，坏了不能让问答不可用 ---


class ExplodingCache:
    """读写一律抛异常的缓存，用来验证问答不依赖缓存可用性。"""

    def get(self, key):
        raise RuntimeError("cache backend down")

    def set(self, key, value, ttl_s=None):
        raise RuntimeError("cache backend down")

    def clear(self):
        raise RuntimeError("cache backend down")


def test_qa_still_works_when_cache_is_broken():
    graph = FakeGraph(rows=({"name": "头痛"},), columns=("name",))
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph,
        cache=ExplodingCache(),
    )
    answer = service.answer("高血压有什么症状")
    assert answer.status is AnswerStatus.OK
    assert answer.cached is False
    assert "头痛" in answer.text


def test_broken_cache_does_not_block_repeated_answers():
    graph = FakeGraph(rows=({"name": "头痛"},), columns=("name",))
    service = QAService(
        linker=make_linker(),
        classifier=IntentClassifier(),
        graph=graph,
        cache=ExplodingCache(),
    )
    first = service.answer("高血压有什么症状")
    second = service.answer("高血压有什么症状")
    assert first.status is AnswerStatus.OK and second.status is AnswerStatus.OK
    # 缓存写失败后没有命中缓存，两次都真实执行
    assert len(graph.queries) == 2

