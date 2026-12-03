from __future__ import annotations

import time

from contexts.medical_qa.application.reindex import ReindexService
from tests.fakes import make_settings


class Report:
    def as_dict(self):
        return {"chunks": 3}


def test_reindex_runs_in_background_and_reports(tmp_path):
    service = ReindexService(make_settings(), runner=lambda settings, reset: Report())
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    result = service.start()
    assert result["status"] == "started"
    for _ in range(50):
        if not service.status()["running"]:
            break
        time.sleep(0.02)
    status = service.status()
    assert status["ok"] is True
    assert status["report"] == {"chunks": 3}
    assert not (tmp_path / "reindex.lock").exists()


def test_reindex_rejects_concurrent_start(tmp_path):
    import threading

    gate = threading.Event()

    def slow(settings, reset):
        gate.wait(2)
        return Report()

    service = ReindexService(make_settings(), runner=slow)
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    assert service.start()["status"] == "started"
    second = service.start()
    assert second["status"] == "already_running"
    gate.set()
    time.sleep(0.1)


def test_reindex_reports_failure(tmp_path):
    def boom(settings, reset):
        raise RuntimeError("disk full")

    service = ReindexService(make_settings(), runner=boom)
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.start()
    for _ in range(50):
        if not service.status()["running"]:
            break
        time.sleep(0.02)
    status = service.status()
    assert status["ok"] is False
    assert status["error"] == "RuntimeError"
    assert "disk full" not in str(status)


def test_success_clears_answer_cache(tmp_path):
    """重建成功后必须回调清缓存，否则旧答案会继续命中（04 §8 R5）。"""
    calls: list[int] = []
    service = ReindexService(
        make_settings(),
        runner=lambda settings, reset: Report(),
        on_success=lambda: calls.append(1),
    )
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.start()
    for _ in range(50):
        if not service.status()["running"]:
            break
        time.sleep(0.02)
    assert service.status()["ok"] is True
    assert calls == [1]


def test_failed_reindex_does_not_clear_cache(tmp_path):
    calls: list[int] = []

    def boom(settings, reset):
        raise RuntimeError("disk full")

    service = ReindexService(
        make_settings(),
        runner=boom,
        on_success=lambda: calls.append(1),
    )
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.start()
    for _ in range(50):
        if not service.status()["running"]:
            break
        time.sleep(0.02)
    assert calls == []


def test_hook_failure_does_not_mark_reindex_failed(tmp_path):
    def broken_hook():
        raise RuntimeError("cache exploded")

    service = ReindexService(
        make_settings(),
        runner=lambda settings, reset: Report(),
        on_success=broken_hook,
    )
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.start()
    for _ in range(50):
        if not service.status()["running"]:
            break
        time.sleep(0.02)
    status = service.status()
    # 重建本身成功；清缓存失败只记日志
    assert status["ok"] is True
    assert status["error"] is None
