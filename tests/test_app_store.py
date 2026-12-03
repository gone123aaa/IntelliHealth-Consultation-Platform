from __future__ import annotations

import sqlite3
from pathlib import Path

from contexts.medical_qa.infrastructure.app_store import AppStore

OLD_SCHEMA = """
CREATE TABLE error_event (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    path TEXT,
    elapsed_ms INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE app_setting (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def write_qa(store: AppStore, index: int, *, status: str = "ok", question: str | None = None) -> None:
    """写入一条问答记录，便于批量构造测试数据。"""
    store.record_qa(
        username="consultant",
        role="user",
        mode="auto",
        route="graph",
        status=status,
        intent="DISEASE_SYMPTOM",
        elapsed_ms=index,
        evidence_count=1,
        degraded=False,
        cached=False,
        question=question if question is not None else f"q{index}",
        answer=f"a{index}",
    )


def test_qa_record_pruned_to_500(tmp_path: Path):
    store = AppStore(tmp_path / "app.db")
    for index in range(510):
        write_qa(store, index)

    assert store.qa_count() == 500
    newest = store.recent_qa(limit=1)[0]
    assert newest["question"] == "q509"
    # 最旧的 10 条被裁掉：id 从 11 开始
    with sqlite3.connect(tmp_path / "app.db") as conn:
        assert conn.execute("SELECT MIN(id) FROM qa_record").fetchone()[0] == 11


def test_qa_record_truncates_long_text(tmp_path: Path):
    store = AppStore(tmp_path / "app.db")
    store.record_qa(
        username="consultant",
        role="user",
        mode=None,
        route=None,
        status="insufficient",
        intent=None,
        elapsed_ms=0,
        evidence_count=0,
        degraded=False,
        cached=False,
        question="问" * 600,
        answer="答" * 2100,
    )
    row = store.recent_qa()[0]
    assert len(row["question"]) == 500
    assert len(row["answer"]) == 2000


def test_recent_qa_filters_and_limit(tmp_path: Path):
    store = AppStore(tmp_path / "app.db")
    for status in ("ok", "degraded", "insufficient", "error"):
        write_qa(store, 1, status=status, question=status)
    assert [row["status"] for row in store.recent_qa(status="poor")] == ["error", "insufficient"]
    assert [row["question"] for row in store.recent_qa(status="ok")] == ["ok"]
    # limit 收敛到 1~200
    assert len(store.recent_qa(limit=0)) == 1
    assert len(store.recent_qa(limit=999)) == 4


def test_qa_handled_toggle_and_clear(tmp_path: Path):
    store = AppStore(tmp_path / "app.db")
    write_qa(store, 1)
    write_qa(store, 2)
    records = store.recent_qa()
    target = records[0]["id"]

    assert store.set_qa_handled(target, True) is True
    assert store.recent_qa(handled=True)[0]["id"] == target
    assert len(store.recent_qa(handled=False)) == 1
    assert store.set_qa_handled(999999, True) is False

    assert store.clear_qa() == 2
    assert store.qa_count() == 0


def test_error_event_migration_on_existing_db(tmp_path: Path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_SCHEMA)
        conn.execute(
            "INSERT INTO error_event (ts, level, code, message, path, elapsed_ms)"
            " VALUES ('2026-01-01T00:00:00Z', 'error', 'legacy', 'old row', '/x', 3)"
        )

    store = AppStore(path)
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(error_event)")}
    assert {"request_id", "detail", "mode"} <= columns

    old = store.recent_errors()[0]
    assert old["code"] == "legacy"
    assert old["request_id"] is None
    assert old["detail"] is None
    assert old["mode"] is None

    store.record_error(
        level="error",
        code="internal_error",
        message="RuntimeError",
        path="/v1/chat",
        elapsed_ms=8,
        request_id="abc12345",
        detail="RuntimeError: boom",
        mode="rag",
    )
    row = store.recent_errors()[0]
    assert row["request_id"] == "abc12345"
    assert row["detail"] == "RuntimeError: boom"
    assert row["mode"] == "rag"
    assert store.recent_errors(level="error")[0]["code"] == "internal_error"
    assert store.recent_errors(level="warning") == []


def test_error_event_pruned_to_500(tmp_path: Path):
    store = AppStore(tmp_path / "app.db")
    for index in range(510):
        store.record_error(level="error", code="code", message=f"m{index}")

    assert len(store.recent_errors(limit=200)) == 200
    with sqlite3.connect(tmp_path / "app.db") as conn:
        total = conn.execute("SELECT COUNT(*) FROM error_event").fetchone()[0]
        newest = conn.execute("SELECT message FROM error_event ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert total == 500
    assert newest == "m509"
