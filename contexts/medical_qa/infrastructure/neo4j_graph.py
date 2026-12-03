"""Neo4j 只读适配器：方言校验 + 只读会话 + 结果归一。

职责：
- 实现 GraphPort：执行领域层生成的查询，主查询为空时自动执行 fallback。
- 实现 EntityCatalogPort：加载并缓存全量实体名称。
- 把 SDK 异常统一转换为 GraphUnavailableError。

主要定义：
- 类：Neo4jGraph / Neo4jEntityCatalog。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Mapping

from contexts.medical_qa.domain.errors import GraphUnavailableError, InvalidQueryError
from contexts.medical_qa.domain.graph.schema import MEDICAL_GRAPH_SCHEMA
from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.model import EntityLabel, GraphQuery, GraphResult, GraphSchema
from contexts.medical_qa.domain.ports import EntityCatalogPort, GraphInspectorPort, GraphPort
from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)

# 只读查询里出现这两种算子，说明语句写漏了标签或写出了笛卡尔积：
# 它们会把整个标签扫一遍再返回空集，语法和结构校验都拦不住
FORBIDDEN_PLAN_OPERATORS = frozenset({"CartesianProduct", "AllNodesScan"})


class Neo4jGraph(GraphPort, GraphInspectorPort):
    """Neo4j 只读查询实现。

    Attributes:
        _settings: 运行配置。
        _driver: 懒创建的驱动实例。
        _lock: 驱动创建锁。
        _schema: 结构白名单缓存。
        _schema_lock: 结构缓存锁。
    """

    def __init__(self, settings: Settings) -> None:
        """保存配置，不立即连接。

        Args:
            settings: 运行配置。
        """
        self._settings = settings
        self._driver = None
        self._lock = threading.Lock()
        self._schema: GraphSchema | None = None
        self._schema_lock = threading.Lock()

    # --- 连接管理 ---
    def _get_driver(self):
        """获取或创建驱动实例（双重检查加锁）。

        Returns:
            Neo4j Driver。
        """
        if self._driver is None:
            with self._lock:
                if self._driver is None:
                    from neo4j import GraphDatabase

                    self._driver = GraphDatabase.driver(
                        self._settings.neo4j_uri,
                        auth=(
                            self._settings.neo4j_user,
                            self._settings.neo4j_password.get_secret_value(),
                        ),
                        connection_timeout=self._settings.neo4j_timeout_s,
                        connection_acquisition_timeout=self._settings.neo4j_timeout_s,
                        max_connection_lifetime=300,
                    )
        return self._driver

    def close(self) -> None:
        """关闭驱动并释放连接。"""
        with self._lock:
            if self._driver is not None:
                self._driver.close()
                self._driver = None

    def healthy(self) -> bool:
        """探测图谱是否可连通。

        Returns:
            True 表示 RETURN 1 成功；失败不抛异常，返回 False。
        """
        try:
            driver = self._get_driver()
            with driver.session(database=self._settings.neo4j_database) as session:
                session.run("RETURN 1").consume()
            return True
        except Exception:
            return False

    def execute(self, query: GraphQuery) -> GraphResult:
        """执行查询，主查询为空时执行 fallback。

        Args:
            query: 领域层生成的查询计划。

        Returns:
            查询结果；fallback 命中时返回 fallback 的结果。

        Raises:
            GraphUnavailableError: 连接失败、超时或服务端报错。
        """
        result = self._run(query)
        if result.empty and query.fallback is not None:
            logger.debug("primary graph query empty, trying fallback")
            result = self._run(query.fallback)
        return result

    def _run(self, query: GraphQuery) -> GraphResult:
        """执行单条查询（内部方法）。

        Args:
            query: 查询计划。

        Returns:
            归一化后的结果。

        Raises:
            GraphUnavailableError: 执行失败。
        """
        cypher = prepare(
            query.cypher,
            limit=query.params.get("limit", 20),
            max_limit=query.max_limit,
        )
        try:
            from neo4j import READ_ACCESS

            driver = self._get_driver()
            # 只读会话：即使语句被绕过校验，服务端也会拒绝写操作
            with driver.session(
                database=self._settings.neo4j_database,
                default_access_mode=READ_ACCESS,
            ) as session:
                record = session.run(
                    cypher,
                    dict(query.params),
                    timeout=query.timeout_s,
                )
                rows = tuple(record.data())
                columns = tuple(record.keys())
        except Exception as exc:
            logger.warning("graph query failed: %s", exc)
            raise GraphUnavailableError("neo4j query failed", cause=exc) from exc
        return GraphResult(rows=rows, columns=columns)


    # --- 结构自省与执行前预演 ---
    def schema(self) -> GraphSchema:
        """返回图谱的结构白名单（进程内 TTL 缓存）。

        Returns:
            标签 / 关系 / 属性名集合。

        Raises:
            GraphUnavailableError: 任一自省查询失败。
        """
        ttl = float(self._settings.graph_schema_ttl_s)
        with self._schema_lock:
            cached = self._schema
        if cached is not None and (time.monotonic() - cached.loaded_at) < ttl:
            return cached

        fresh = GraphSchema(
            labels=frozenset(self._introspect("CALL db.labels() YIELD label RETURN label AS name")),
            relations=frozenset(
                self._introspect(
                    "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType AS name"
                )
            ),
            properties=frozenset(
                self._introspect("CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey AS name")
            ),
            # 边与属性归属取自「喂给模型的那份声明」：告诉模型什么，就只接受什么，
            # 两者不会分叉（live 库里的标签/关系/属性名仍以自省为准）
            edges=frozenset(MEDICAL_GRAPH_SCHEMA.relation_edges),
            node_properties={
                label: frozenset(names)
                for label, names in MEDICAL_GRAPH_SCHEMA.property_map.items()
            },
            loaded_at=time.monotonic(),
        )
        with self._schema_lock:
            self._schema = fresh
        logger.info(
            "graph schema loaded: %d labels / %d relations / %d properties",
            len(fresh.labels),
            len(fresh.relations),
            len(fresh.properties),
        )
        return fresh

    def _introspect(self, cypher: str) -> tuple[str, ...]:
        """执行内部自省查询。

        注意：这类语句含 `CALL`，会被 `validator` 判为不安全，因此**不经过**
        `prepare()`；它们是不含用户输入的常量语句。

        Args:
            cypher: 固定的自省语句。

        Returns:
            名称为字符串元组。

        Raises:
            GraphUnavailableError: 连接或查询失败。
        """
        try:
            from neo4j import READ_ACCESS

            driver = self._get_driver()
            with driver.session(
                database=self._settings.neo4j_database,
                default_access_mode=READ_ACCESS,
            ) as session:
                rows = session.run(cypher, timeout=self._settings.neo4j_timeout_s).data()
        except Exception as exc:
            raise GraphUnavailableError("graph schema query failed", cause=exc) from exc
        return tuple(str(row["name"]) for row in rows if row.get("name"))

    def explain(self, query: GraphQuery) -> None:
        """让服务端解析语句但不执行（`EXPLAIN`），并检查执行计划。

        只验语法不够：写漏标签的 `MATCH (d)-[:has_symptom]->(s) WHERE s.name = $name`
        语法、白名单、返回列全都过得去，但要先把 Disease 全扫一遍。

        Args:
            query: 待预演的查询计划。

        Raises:
            InvalidQueryError: 语法或结构被服务端拒绝，或计划里出现禁用算子。
            GraphUnavailableError: 连接失败、鉴权失败或超时。
        """
        cypher = prepare(
            query.cypher,
            limit=query.params.get("limit", 20),
            max_limit=query.max_limit,
        )
        try:
            from neo4j import READ_ACCESS

            driver = self._get_driver()
            with driver.session(
                database=self._settings.neo4j_database,
                default_access_mode=READ_ACCESS,
            ) as session:
                summary = session.run(
                    f"EXPLAIN {cypher}", dict(query.params), timeout=query.timeout_s
                ).consume()
        except Exception as exc:
            if _looks_unreachable(exc):
                raise GraphUnavailableError("graph explain failed", cause=exc) from exc
            raise InvalidQueryError("cypher rejected by server", cause=exc) from exc

        banned = sorted(plan_operators(summary.plan) & FORBIDDEN_PLAN_OPERATORS)
        if banned:
            raise InvalidQueryError(f"plan rejected: {', '.join(banned)}")


def plan_operators(plan: Mapping[str, Any] | None) -> set[str]:
    """递归收集执行计划里的算子类型。

    服务端返回的算子名带数据库后缀（`AllNodesScan@test`），这里统一剥掉，
    否则白名单永远匹配不上、检查形同虚设。

    Args:
        plan: `ResultSummary.plan` 的根节点，可能为 None。

    Returns:
        不带数据库后缀的算子类型集合；没有计划时为空集合。
    """
    if not plan:
        return set()
    operator = str(plan.get("operatorType", "")).split("@", 1)[0]
    seen = {operator} if operator else set()
    for child in plan.get("children") or ():
        seen |= plan_operators(child)
    return seen


def _looks_unreachable(exc: BaseException) -> bool:
    """判断异常是否属于"连不上/没权限"，而非语句本身有问题。

    Args:
        exc: 底层 SDK 抛出的异常。

    Returns:
        True 表示应归类为图谱不可用。
    """
    name = type(exc).__name__
    return name in {"ServiceUnavailable", "SessionExpired", "AuthError", "DriverError"}


class Neo4jEntityCatalog(EntityCatalogPort):
    """实体名称目录：启动后首次使用时加载并缓存，供实体链接。

    Attributes:
        _graph: 图谱适配器。
        _names: 已缓存的名称目录。
        _lock: 加载锁。
    """

    def __init__(self, graph: Neo4jGraph) -> None:
        """保存图谱引用。

        Args:
            graph: Neo4j 图谱适配器。
        """
        self._graph = graph
        self._names: Mapping[EntityLabel, tuple[str, ...]] | None = None
        self._lock = threading.Lock()

    def names(self) -> Mapping[EntityLabel, tuple[str, ...]]:
        """返回全量实体名称（首次调用加载并缓存）。

        Returns:
            {实体标签: 名称元组}。

        Raises:
            GraphUnavailableError: 加载失败。
        """
        if self._names is not None:
            return self._names
        with self._lock:
            if self._names is not None:
                return self._names
            self._names = self._load()
            return self._names

    def _load(self) -> Mapping[EntityLabel, tuple[str, ...]]:
        """从图谱逐标签拉取名称。

        Returns:
            {实体标签: 名称元组}。

        Raises:
            GraphUnavailableError: 任一标签查询失败。
        """
        from contexts.medical_qa.domain.model import GraphQuery

        loaded: dict[EntityLabel, tuple[str, ...]] = {}
        for label in EntityLabel:
            # 内部字典加载放宽 LIMIT（用户问答仍受 50 行限制）
            result = self._graph.execute(
                GraphQuery(
                    cypher=f"MATCH (n:{label.value}) RETURN n.name AS name",
                    params={"limit": 200_000},
                    max_limit=200_000,
                )
            )
            names = tuple(
                str(row["name"])
                for row in result.rows
                if row.get("name") is not None and str(row["name"]).strip()
            )
            loaded[label] = names
        logger.info("entity catalog loaded: %s", {k.value: len(v) for k, v in loaded.items()})
        return loaded

    def invalidate(self) -> None:
        """清空名称缓存（图谱数据变更后调用）。"""
        self._names = None
