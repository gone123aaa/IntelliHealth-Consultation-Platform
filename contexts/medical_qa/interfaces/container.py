"""依赖装配：把配置、适配器与用例组装成容器。

职责：
- 生产环境用真实适配器装配 QAService 与健康检查器。
- 测试可整体替换 Container，避免触碰外部依赖。

主要定义：
- 数据类：Container。
- 函数：build_container。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Mapping

from contexts.medical_qa.application.agent import MultiHopAgent
from contexts.medical_qa.application.executor.agent_executor import AgentExecutor, DagFallback
from contexts.medical_qa.application.executor.graph_executor import GraphExecutor
from contexts.medical_qa.application.graph_recall import GraphRecall
from contexts.medical_qa.application.executor.hybrid_executor import HybridExecutor
from contexts.medical_qa.application.tools import ToolBox
from contexts.medical_qa.application.linker import LazyEntityLinker
from contexts.medical_qa.application.qa_service import QAService
from contexts.medical_qa.application.rag_service import RagAnswerService
from contexts.medical_qa.application.reindex import ReindexService
from contexts.medical_qa.application.singleflight import SingleFlight
from contexts.medical_qa.domain.graph.nl2cypher import NL2Cypher
from contexts.medical_qa.domain.intent.classifier import IntentClassifier
from contexts.medical_qa.domain.rag.retriever import HybridRetriever
from contexts.medical_qa.infrastructure.aliases import load_aliases
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
from contexts.medical_qa.infrastructure.cache import TtlCache
from contexts.medical_qa.infrastructure.config import Settings, get_settings
from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
from contexts.medical_qa.infrastructure.health import HealthChecker, build_health_checker, deep_probe
from contexts.medical_qa.infrastructure.llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore
from contexts.medical_qa.infrastructure.neo4j_graph import Neo4jEntityCatalog, Neo4jGraph

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """应用依赖容器。

    Attributes:
        settings: 运行配置。
        health: 健康检查器（测试可替换为假实现）。
        qa: 问答用例；未装配时为 None。
        reindex: 向量库重建服务；未装配时为 None。
        warmup: 启动预热动作（建索引/加载模型）；测试容器可不提供。
        apply_settings: 在线更新运行参数（配置热改）；测试容器可不提供。
    """

    settings: Settings
    health: HealthChecker
    qa: QAService | None = None
    reindex: ReindexService | None = None
    warmup: Callable[[], None] | None = None
    apply_settings: Callable[[Mapping[str, float | int]], None] | None = None


def run_warmup(tasks: Mapping[str, Callable[[], None]]) -> list[str]:
    """依次执行预热任务，单项失败只记日志。

    预热是加速手段，不是启动条件：任何一项失败都不能阻止服务起来。

    Args:
        tasks: 名称 → 无参可调用对象。

    Returns:
        成功执行的名称列表。
    """
    done: list[str] = []
    for name, task in tasks.items():
        try:
            task()
            done.append(name)
        except Exception:
            logger.warning("warmup task failed: %s", name, exc_info=True)
    return done


def build_container(settings: Settings | None = None) -> Container:
    """按配置装配全部依赖。

    Args:
        settings: 运行配置；None 时读取全局配置。

    Returns:
        可直接交给 create_app 的 Container。
    """
    settings = settings or get_settings()

    graph = Neo4jGraph(settings)
    catalog = Neo4jEntityCatalog(graph)
    linker = LazyEntityLinker(
        catalog, aliases=load_aliases(settings.resolve("dict") / "entity_aliases.json")
    )

    llm = DeepSeekLLM(settings)
    embedder = BgeM3Embedder(settings)
    # 这三个适配器要在深检里复用：同一实例才能反映在线进程真实状态，
    # 另起一个嵌入模型会直接让内存翻倍。
    vector_store = MilvusVectorStore(settings)
    bm25 = Bm25Index(settings.bm25_path)
    retriever = HybridRetriever(
        embedder,
        vector_store,
        bm25,
        recall_top_k=settings.vector_topk,
        rrf_k=settings.rrf_k,
        final_top_k=settings.final_topk,
        min_score=settings.retrieval_min_score,
        lexical_rerank=settings.retrieval_lexical_rerank,
    )
    rag = RagAnswerService(
        retriever,
        llm,
        top_k=settings.final_topk,
        temperature=settings.rag_temperature,
        neighbor_lookup=bm25.neighbors if settings.retrieval_expand_neighbors else None,
    )

    classifier = IntentClassifier()
    agent = MultiHopAgent(
        graph,
        retriever,
        llm,
        graph_limit=settings.graph_topk,
        doc_top_k=settings.final_topk,
    )
    # 三处调用方共用一套召回：graph 模式、hybrid 的图谱段、agent 的两个图谱工具。
    # 生成器与召回各只建一个实例（改造前 NL2Cypher 建了三个，校验/取名逻辑两份）。
    planner = (
        NL2Cypher(llm, limit=settings.graph_topk, timeout_s=settings.nl2cypher_timeout_s)
        if settings.llm_configured
        else None
    )
    recall = GraphRecall(
        graph,
        linker=linker,
        classifier=classifier,
        inspector=graph,
        planner=planner,
        limit=settings.graph_topk,
        max_retry=settings.nl2cypher_max_retry,
        gate_mode=settings.graph_recall_gate,
    )
    graph_executor = GraphExecutor(
        recall=recall,
        llm=llm,
        allow_nl2cypher=settings.graph_nl2cypher,
    )
    # hybrid 的图谱段：不摘要（避免融合前多花一次 LLM），兜底开关独立
    graph_segmenter = GraphExecutor(
        recall=recall,
        llm=None,
        allow_nl2cypher=settings.hybrid_nl2cypher,
    )
    hybrid_executor = HybridExecutor(
        graph_segmenter,
        retriever,
        llm,
        doc_top_k=settings.hybrid_doc_top_k,
        evidence_limit=3,
    )
    toolbox = ToolBox(
        graph,
        retriever,
        recall=recall,
        limit=settings.graph_topk,
        doc_top_k=4,
    )
    agent_executor = AgentExecutor(
        llm if settings.llm_configured else None,
        toolbox,
        fallback=DagFallback(linker, classifier, agent) if agent is not None else None,
        max_steps=settings.agent_max_steps,
        max_tool_calls=settings.agent_max_tool_calls,
        timeout_s=settings.agent_timeout_s,
    )
    qa = QAService(
        linker=linker,
        classifier=classifier,
        graph=graph,
        llm=llm,
        rag=rag,
        agent=agent,
        cache=TtlCache(settings.cache_ttl_s, settings.cache_maxsize),
        singleflight=SingleFlight() if settings.request_singleflight else None,
        graph_limit=settings.graph_topk,
        graph_executor=graph_executor,
        hybrid_executor=hybrid_executor,
        agent_executor=agent_executor,
        auto_strategy=settings.auto_strategy,
    )
    def apply_settings(values: Mapping[str, float | int]) -> None:
        """把配置覆盖应用到在线的执行器与检索器。

        只处理白名单里的项：它们都在每次 `run()` 时读取，改完立即生效。

        Args:
            values: 配置键 → 已转换类型的值。
        """
        agent_executor.apply_overrides(
            timeout_s=values.get("agent_timeout_s"),  # type: ignore[arg-type]
            max_steps=values.get("agent_max_steps"),  # type: ignore[arg-type]
        )
        hybrid_executor.apply_overrides(doc_top_k=values.get("hybrid_doc_top_k"))  # type: ignore[arg-type]
        retriever.apply_overrides(min_score=values.get("retrieval_min_score"))  # type: ignore[arg-type]
        gate_mode = values.get("graph_recall_gate")
        if gate_mode is not None:
            # 三个调用方共用同一个召回实例，改一次即全生效
            recall.apply_overrides(gate_mode=int(gate_mode))

    def milvus_deep() -> str:
        """深检向量库：真的查一次集合行数。"""
        return f"集合可查询，{vector_store.count()} 条"

    def bm25_deep() -> str:
        """深检 BM25：确保索引已加载并取文档数。"""
        bm25.ensure_loaded()
        return f"索引已加载，{bm25.count()} 篇"

    def embedding_deep() -> str:
        """深检向量模型：真的编码一次短文本。"""
        vector = embedder.embed_query("健康")
        return f"模型可用，维度 {len(vector)}"

    def llm_deep() -> str:
        """深检大模型：以 max_tokens=1 真实调用一次，超时 8 秒。"""
        started = time.perf_counter()
        model = llm.ping(timeout_s=8.0)
        return f"调用成功，模型 {model}，{int((time.perf_counter() - started) * 1000)} ms"

    def after_reindex_success() -> None:
        """重建成功后重载 BM25 并清空回答缓存。

        重载失败只记日志：重建本身已经成功，不能让一个附属步骤把它标成失败。
        """
        try:
            bm25.reload()
        except Exception:
            logger.warning("bm25 reload failed after reindex", exc_info=True)
        qa.clear_cache()

    return Container(
        settings=settings,
        health=build_health_checker(
            settings,
            deep_probes={
                "milvus": deep_probe(milvus_deep),
                "bm25": deep_probe(bm25_deep),
                "embedding": deep_probe(embedding_deep),
                "llm": deep_probe(llm_deep),
            },
        ),
        qa=qa,
        # 重建成功后重载 BM25 并清空回答缓存，避免旧索引/旧答案继续命中
        reindex=ReindexService(settings, on_success=after_reindex_success),
        # 启动预热：实体目录、向量模型、向量库/BM25 索引都是懒加载，
        # 不预热的话首个请求要等十几秒
        warmup=lambda: run_warmup(
            {
                "entity_catalog": linker.warmup,
                "embedding": embedder.warmup,
                # 打开 Milvus 集合与 BM25 索引（顺序依赖上面的 embedding）
                "retrieval": lambda: retriever.search("预热", top_k=1),
            }
        ),
        apply_settings=apply_settings,
    )
