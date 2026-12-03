"""健康检查：浅检与深检探针、异常隔离与结果缓存。

职责：
- 浅检把 Neo4j、向量索引、BM25 索引、模型目录与 LLM 配置封装成廉价探针。
- 深检真的查一次向量库、加载一次 BM25、编码一次文本、调一次模型，复用在线适配器。
- 任一探针异常只标记为不可用，不影响健康接口本身。
- 浅检缓存 5 秒，深检单独缓存 60 秒，避免频繁轮询给依赖造成压力。

主要定义：
- 数据类：ProbeResult / HealthReport。
- 类：HealthChecker。
- 函数：deep_probe / _neo4j_probe / _file_probe / build_health_checker。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from contexts.medical_qa.infrastructure.config import Settings


@dataclass(slots=True)
class ProbeResult:
    """单个依赖探针的结果。

    Attributes:
        ok: 是否可用。
        detail: 可展示的简短说明。
        elapsed_ms: 探针耗时（毫秒）。
    """

    ok: bool
    detail: str | None = None
    elapsed_ms: int = 0


@dataclass(slots=True)
class HealthReport:
    """一次健康检查的汇总结果。

    Attributes:
        status: ok / degraded。
        ready: 是否达到可服务状态。
        components: 各组件明细。
        version: 应用版本。
    """

    status: str  # ok | degraded
    ready: bool
    components: dict[str, dict] = field(default_factory=dict)
    version: str = ""

    def as_dict(self) -> dict:
        """转换为可序列化字典。

        Returns:
            含 status/ready/version/components 的字典。
        """
        return {
            "status": self.status,
            "ready": self.ready,
            "version": self.version,
            "components": self.components,
        }


class HealthChecker:
    """聚合各依赖探针；探针异常不外泄，只标记为不可用。

    Attributes:
        _probes: 组件名 → 浅检探针函数。
        _deep_probes: 组件名 → 深检探针函数；None 表示未装配深检。
        _required: 必需组件集合。
        _version: 应用版本。
        _cache_ttl_s: 浅检结果缓存秒数。
        _deep_cache_ttl_s: 深检结果缓存秒数。
        _cached: 缓存的浅检报告。
        _cached_at: 浅检缓存时间（monotonic）。
        _deep_cached: 缓存的深检报告。
        _deep_cached_at: 深检缓存时间（monotonic）。
    """

    def __init__(
        self,
        probes: dict[str, Callable[[], ProbeResult]],
        required: set[str],
        version: str = "",
        cache_ttl_s: float = 5.0,
        deep_probes: dict[str, Callable[[], ProbeResult]] | None = None,
        deep_cache_ttl_s: float = 60.0,
    ) -> None:
        """初始化健康检查器。

        Args:
            probes: 组件名 → 浅检探针函数。
            required: 必需组件集合，任一不可用即 degraded。
            version: 应用版本。
            cache_ttl_s: 浅检结果缓存秒数。
            deep_probes: 组件名 → 深检探针函数；None 表示未装配深检。
            deep_cache_ttl_s: 深检结果缓存秒数。
        """
        self._probes = probes
        self._deep_probes = deep_probes
        self._required = required
        self._version = version
        self._cache_ttl_s = cache_ttl_s
        self._deep_cache_ttl_s = deep_cache_ttl_s
        self._cached: HealthReport | None = None
        self._cached_at = 0.0
        self._deep_cached: HealthReport | None = None
        self._deep_cached_at = 0.0

    def check(self, force: bool = False, deep: bool = False) -> HealthReport:
        """执行一次健康检查。

        Args:
            force: 为 True 时跳过缓存强制探测。
            deep: 为 True 且装配了深检探针时执行深检；否则退回浅检。

        Returns:
            汇总后的 HealthReport。
        """
        now = time.monotonic()
        use_deep = deep and bool(self._deep_probes)
        cached = self._deep_cached if use_deep else self._cached
        cached_at = self._deep_cached_at if use_deep else self._cached_at
        ttl = self._deep_cache_ttl_s if use_deep else self._cache_ttl_s
        if not force and cached is not None and now - cached_at < ttl:
            return cached

        probes = self._deep_probes if use_deep else self._probes
        components: dict[str, dict] = {}
        required_ok = True
        any_ok = False
        for name, probe in probes.items():
            started = time.perf_counter()
            try:
                result = probe()
            except Exception:  # 探针自身故障不能影响健康接口
                result = ProbeResult(ok=False, detail="unavailable")
            elapsed = int((time.perf_counter() - started) * 1000)
            components[name] = {
                "ok": result.ok,
                "detail": result.detail if result.ok else (result.detail or "unavailable"),
                "elapsed_ms": result.elapsed_ms or elapsed,
            }
            any_ok = any_ok or result.ok
            if name in self._required and not result.ok:
                required_ok = False
        # 两路检索都不可用等于资料查询全废，整体不能报 ok（需求 12.1）。
        # 只在装配了完整检索探针时判断，避免影响自定义探针的用法。
        retrieval = ("milvus", "bm25")
        if all(key in components for key in retrieval) and not any(
            components.get(key, {}).get("ok") for key in retrieval
        ):
            required_ok = False
        # 必需组件全部可用且至少一个探针成功，才算 ok
        status = "ok" if required_ok and any_ok else "degraded"
        report = HealthReport(
            status=status,
            ready=required_ok and any_ok,
            components=components,
            version=self._version,
        )
        if use_deep:
            self._deep_cached = report
            self._deep_cached_at = now
        else:
            self._cached = report
            self._cached_at = now
        return report


def deep_probe(action: Callable[[], str]) -> Callable[[], ProbeResult]:
    """把一次真实调用包装成深检探针。

    失败时只暴露底层异常类名（不含消息），既能让运维判断原因，又不泄露连接串等细节。

    Args:
        action: 无参可调用对象，成功时返回可展示的说明文本。

    Returns:
        无参探针函数，自带耗时统计与异常隔离。
    """

    def probe() -> ProbeResult:
        started = time.perf_counter()
        try:
            detail = action()
            ok = True
        except Exception as exc:
            cause = exc.__cause__ or exc
            detail = type(cause).__name__
            ok = False
        return ProbeResult(
            ok=ok,
            detail=detail,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    return probe


def _neo4j_probe(settings: Settings) -> Callable[[], ProbeResult]:
    """构造 Neo4j 连通性探针。

    Args:
        settings: 运行配置。

    Returns:
        无参探针函数，执行一次 RETURN 1。
    """

    def probe() -> ProbeResult:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(
                settings.neo4j_user,
                settings.neo4j_password.get_secret_value(),
            ),
            connection_timeout=settings.health_timeout_s,
            connection_acquisition_timeout=settings.health_timeout_s,
        )
        try:
            with driver.session(database=settings.neo4j_database) as session:
                session.run("RETURN 1").consume()
            return ProbeResult(ok=True, detail="connected")
        finally:
            driver.close()

    return probe


def _file_probe(
    path: Path,
    ok_detail: str,
    missing_detail: str,
    *,
    kind: str = "file",
) -> Callable[[], ProbeResult]:
    """构造文件/目录存在性探针（只查文件，不加载、不连接）。

    Args:
        path: 要检查的路径。
        ok_detail: 存在时展示的说明，必须写明「未做真实校验」。
        missing_detail: 缺失时展示的说明。
        kind: file 只认同文件 / dir 只认同目录 / any 只要存在即可。

    Returns:
        无参探针函数。
    """

    def probe() -> ProbeResult:
        if kind == "any":
            exists = path.exists()
        elif kind == "dir":
            exists = path.is_dir()
        else:
            exists = path.is_file()
        if exists:
            return ProbeResult(ok=True, detail=ok_detail)
        return ProbeResult(ok=False, detail=missing_detail)

    return probe


def build_health_checker(
    settings: Settings,
    *,
    deep_probes: dict[str, Callable[[], ProbeResult]] | None = None,
) -> HealthChecker:
    """按配置组装健康检查器。

    Args:
        settings: 运行配置。
        deep_probes: 组件名 → 深检探针；由容器用在线适配器构造，避免重复加载模型。
            未提供时深检退回浅检；提供时自动用浅检的 neo4j 探针补齐（两者相同）。

    Returns:
        含 neo4j/milvus/bm25/embedding/llm 五个探针的 HealthChecker（仅 neo4j 为必需）。
    """
    probes: dict[str, Callable[[], ProbeResult]] = {
        "neo4j": _neo4j_probe(settings),
        "milvus": _file_probe(
            settings.milvus_path,
            "索引文件已就绪（未连接校验）",
            "索引文件缺失",
            kind="any",
        ),
        "bm25": _file_probe(
            settings.bm25_path,
            "BM25 索引文件已就绪（未加载校验）",
            "BM25 索引文件缺失",
        ),
        # 嵌入模型缺失会让向量路整条失效，之前没有任何探针覆盖它
        "embedding": _file_probe(
            settings.resolve(settings.embedding_model_path),
            "模型目录已就绪（未加载校验）",
            "模型目录缺失",
            kind="dir",
        ),
        "llm": lambda: ProbeResult(
            ok=settings.llm_configured,
            detail="密钥已配置（未调用）" if settings.llm_configured else "未配置密钥",
        ),
    }
    deep: dict[str, Callable[[], ProbeResult]] | None = None
    if deep_probes is not None:
        deep = dict(deep_probes)
        # neo4j 的深检就是浅检：同样跑一次 RETURN 1
        deep.setdefault("neo4j", probes["neo4j"])
    return HealthChecker(
        probes=probes,
        required={"neo4j"},
        version=settings.app_version,
        deep_probes=deep,
    )
