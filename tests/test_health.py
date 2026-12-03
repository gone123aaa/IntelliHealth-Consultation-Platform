from __future__ import annotations

from contexts.medical_qa.infrastructure.health import HealthChecker, ProbeResult, deep_probe
from tests.fakes import bad_probe, ok_probe


def test_all_healthy():
    checker = HealthChecker(
        {"neo4j": ok_probe(), "milvus": ok_probe()}, required={"neo4j"}, version="1.0.0"
    )
    report = checker.check()
    assert report.status == "ok"
    assert report.ready is True
    assert report.version == "1.0.0"
    assert set(report.components) == {"neo4j", "milvus"}
    assert all(c["ok"] for c in report.components.values())


def test_required_down_is_degraded():
    checker = HealthChecker(
        {"neo4j": bad_probe("refused"), "milvus": ok_probe()}, required={"neo4j"}
    )
    report = checker.check()
    assert report.status == "degraded"
    assert report.ready is False
    assert report.components["neo4j"]["detail"] == "refused"


def test_optional_down_keeps_service_ok():
    checker = HealthChecker(
        {"neo4j": ok_probe(), "milvus": bad_probe("not built")}, required={"neo4j"}
    )
    report = checker.check()
    assert report.status == "ok"
    assert report.components["milvus"]["ok"] is False


def test_probe_exception_is_contained():
    def boom():
        raise RuntimeError("secret internals")

    checker = HealthChecker({"neo4j": boom}, required={"neo4j"})
    report = checker.check()
    assert report.status == "degraded"
    assert "secret internals" not in str(report.components)


def test_probe_elapsed_recorded():
    checker = HealthChecker({"neo4j": ok_probe()}, required={"neo4j"})
    detail = checker.check().components["neo4j"]
    assert detail["elapsed_ms"] >= 0


def test_both_retrieval_channels_down_is_degraded():
    # 两路检索全挂 = 资料查询全废，不能对外报 ok（需求 12.1）
    checker = HealthChecker(
        {"neo4j": ok_probe(), "milvus": bad_probe("not built"), "bm25": bad_probe("not built")},
        required={"neo4j"},
    )
    report = checker.check()
    assert report.status == "degraded"
    assert report.ready is False


def test_one_retrieval_channel_alive_keeps_service_ok():
    checker = HealthChecker(
        {"neo4j": ok_probe(), "milvus": ok_probe(), "bm25": bad_probe("not built")},
        required={"neo4j"},
    )
    report = checker.check()
    assert report.status == "ok"
    assert report.components["bm25"]["ok"] is False


def test_report_is_memoized_for_ttl():
    calls = {"n": 0}

    def probe():
        from contexts.medical_qa.infrastructure.health import ProbeResult

        calls["n"] += 1
        return ProbeResult(ok=True)

    checker = HealthChecker({"neo4j": probe}, required={"neo4j"}, cache_ttl_s=30)
    checker.check()
    checker.check()
    assert calls["n"] == 1
    checker.check(force=True)
    assert calls["n"] == 2


def test_deep_check_uses_deep_probes_and_separate_cache():
    calls = {"shallow": 0, "deep": 0}

    def shallow():
        calls["shallow"] += 1
        return ProbeResult(ok=True, detail="shallow")

    def deep():
        calls["deep"] += 1
        return ProbeResult(ok=True, detail="deep")

    checker = HealthChecker(
        {"neo4j": shallow},
        required={"neo4j"},
        cache_ttl_s=30,
        deep_probes={"neo4j": deep},
        deep_cache_ttl_s=30,
    )
    assert checker.check().components["neo4j"]["detail"] == "shallow"
    assert checker.check(deep=True).components["neo4j"]["detail"] == "deep"
    checker.check()
    checker.check(deep=True)
    # 两套缓存互不覆盖
    assert calls == {"shallow": 1, "deep": 1}


def test_deep_check_falls_back_to_shallow_without_deep_probes():
    checker = HealthChecker({"neo4j": ok_probe()}, required={"neo4j"})
    assert checker.check(deep=True).status == "ok"


def test_deep_probe_reports_cause_class_only():
    def action():
        raise RuntimeError("outer detail") from ValueError("inner detail")

    result = deep_probe(action)()
    assert result.ok is False
    assert result.detail == "ValueError"
    assert result.elapsed_ms >= 0
