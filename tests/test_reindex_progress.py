"""重建服务的可观测性：进度、空语料、失败上报与上次构建信息。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from contexts.medical_qa.application import reindex as reindex_module
from contexts.medical_qa.application.reindex import ReindexService
from tests.fakes import make_settings


class Report:
    def __init__(self, chunks: int = 3) -> None:
        self.chunks = chunks

    def as_dict(self) -> dict:
        return {"files": 1, "chunks": self.chunks, "elapsed_s": 1.2}


def wait_done(service: ReindexService) -> dict:
    """轮询到重建结束，返回最终状态。"""
    for _ in range(300):
        status = service.status()
        if not status["running"]:
            return status
        time.sleep(0.01)
    raise AssertionError("reindex did not finish in time")


def test_progress_is_visible_while_running(tmp_path: Path):
    gate = threading.Event()

    def runner(settings, reset, on_progress=None):
        on_progress(2, 8)
        gate.wait(2)
        return Report(8)

    service = ReindexService(make_settings(), runner=runner)
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.start()
    progress = service.status()["progress"]
    for _ in range(200):
        progress = service.status()["progress"]
        if progress["done"] == 2:
            break
        time.sleep(0.01)
    assert progress == {"done": 2, "total": 8, "phase": "embedding"}
    assert service.status()["running"] is True

    gate.set()
    status = wait_done(service)
    assert status["ok"] is True
    assert status["progress"] == {"done": 2, "total": 8, "phase": "done"}


def test_empty_corpus_is_failure(tmp_path: Path):
    reported: list[dict] = []
    service = ReindexService(make_settings(), runner=lambda settings, reset: Report(0))
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.set_error_reporter(lambda **kwargs: reported.append(kwargs))
    service.start()
    status = wait_done(service)

    assert status["ok"] is False
    assert status["error"] == "empty_corpus"
    assert status["error_detail"] == "data/ 下没有可解析的 PDF，未做改动"
    assert status["progress"]["phase"] == "failed"
    assert reported and reported[0]["code"] == "reindex_failed"


def test_failure_calls_error_reporter(tmp_path: Path):
    reported: list[dict] = []

    def boom(settings, reset):
        raise RuntimeError("disk full")

    service = ReindexService(make_settings(), runner=boom)
    service._lock_path = tmp_path / "reindex.lock"  # type: ignore[attr-defined]
    service.set_error_reporter(lambda **kwargs: reported.append(kwargs))
    service.start()
    status = wait_done(service)

    # 状态接口不暴露内部消息，完整信息只进管理员异常日志
    assert status["ok"] is False
    assert status["error"] == "RuntimeError"
    assert status["error_detail"] == "RuntimeError"
    assert "disk full" not in str(status)
    assert reported[0]["level"] == "error"
    assert reported[0]["code"] == "reindex_failed"
    assert reported[0]["path"] == "/v1/admin/reindex"
    assert "disk full" in reported[0]["detail"]


def test_status_includes_last_build(tmp_path: Path, monkeypatch):
    manifest = tmp_path / "ingest_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "created_at": "2026-12-03T10:00:00",
                "collection": "medical_chunks",
                "files": ["a.pdf"],
                "report": {"files": 1, "chunks": 42, "elapsed_s": 9.5},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(reindex_module, "_manifest_path", lambda _settings: manifest)
    status = ReindexService(make_settings()).status()
    assert status["last_build"] == {
        "created_at": "2026-12-03T10:00:00",
        "files": 1,
        "chunks": 42,
        "elapsed_s": 9.5,
        "collection": "medical_chunks",
    }

    manifest.write_text("{not json", encoding="utf-8")
    assert ReindexService(make_settings()).status()["last_build"] is None


def test_status_without_manifest_returns_none(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(reindex_module, "_manifest_path", lambda _settings: tmp_path / "missing.json")
    status = ReindexService(make_settings()).status()
    assert status["last_build"] is None
    assert status["progress"] == {"done": 0, "total": 0, "phase": "idle"}
    assert status["error_detail"] is None
