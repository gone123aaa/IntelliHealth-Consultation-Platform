"""应用侧 SQLite 存储：异常事件、问答记录与配置覆盖。

职责：
- 建表与幂等迁移（旧库自动补齐 error_event 的新列）。
- 异常事件：写入、按条件查询，只保留最近 500 条。
- 问答记录：保存问题与回答原文，只保留最近 500 条，供管理员发现「答不了」的问题。
- 配置覆盖项（`.env` 之上的稀疏覆盖）。

设计取舍：
- 用标准库 `sqlite3` 而不是 ORM：三张表、迁移只有加列，少一层依赖比多一层抽象划算。
- **error_event 不存用户问题原文**：只记路径、错误码、异常类型与耗时。
- **qa_record 存问题与回答原文**：要定位「答不了」的问题必须看原文；因此该表只对管理员开放，
  固定保留最近 500 条并提供一键清空，避免咨询内容无限堆积。
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# 两张日志表都只保留最近这么多行：演示环境不需要长期归档，也不该无限增长。
_KEEP_ROWS = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS error_event (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    path TEXT,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    request_id TEXT,
    detail TEXT,
    mode TEXT
);
CREATE INDEX IF NOT EXISTS idx_error_event_ts ON error_event(ts DESC);

CREATE TABLE IF NOT EXISTS qa_record (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    mode TEXT,
    route TEXT,
    status TEXT NOT NULL,
    intent TEXT,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    evidence_count INTEGER NOT NULL DEFAULT 0,
    degraded INTEGER NOT NULL DEFAULT 0,
    cached INTEGER NOT NULL DEFAULT 0,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    handled INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_qa_record_ts ON qa_record(ts DESC);

CREATE TABLE IF NOT EXISTS app_setting (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

# 允许在线修改的配置项白名单：这些值在每次请求时被读取，改完即生效。
EDITABLE_SETTINGS: dict[str, type] = {
    "agent_timeout_s": float,
    "agent_max_steps": int,
    "hybrid_doc_top_k": int,
    "retrieval_min_score": float,
}


def _now() -> str:
    """返回 UTC 时间戳字符串。

    Returns:
        `YYYY-MM-DDTHH:MM:SSZ` 形式的时间。
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AppStore:
    """SQLite 读写封装。

    Attributes:
        _path: 数据库文件路径。
        _lock: 串行化写入的进程内锁。
    """

    def __init__(self, path: Path) -> None:
        """初始化、建表并补齐旧库缺失的列。

        Args:
            path: 数据库文件路径；父目录不存在会自动创建。
        """
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        """打开一个连接。

        Returns:
            sqlite3 连接，行以字典方式访问。
        """
        conn = sqlite3.connect(self._path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _migrate(self) -> None:
        """幂等补齐旧库缺失的列。

        `CREATE TABLE IF NOT EXISTS` 不会给已存在的表加列，而线上库是服务直接创建的，
        所以只能读 `PRAGMA table_info` 后逐列 `ALTER TABLE`。
        """
        additions = {"request_id": "TEXT", "detail": "TEXT", "mode": "TEXT"}
        with self._lock, self._connect() as conn:
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(error_event)")}
            for column, ddl in additions.items():
                if column not in existing:
                    # 列名与类型都是本模块的常量，不来自外部输入
                    conn.execute(f"ALTER TABLE error_event ADD COLUMN {column} {ddl}")

    def _prune(self, conn: sqlite3.Connection, table: str) -> None:
        """只保留表中 id 最大的 `_KEEP_ROWS` 行。

        Args:
            conn: 已打开的连接（调用方负责加锁与提交）。
            table: 表名，只允许本模块内部常量传入。
        """
        conn.execute(
            f"DELETE FROM {table} WHERE id NOT IN"
            f" (SELECT id FROM {table} ORDER BY id DESC LIMIT {_KEEP_ROWS})"
        )

    # --- 异常事件 ---
    def record_error(
        self,
        *,
        level: str,
        code: str,
        message: str,
        path: str | None = None,
        elapsed_ms: int = 0,
        request_id: str | None = None,
        detail: str | None = None,
        mode: str | None = None,
    ) -> None:
        """写入一条异常事件。

        存储失败不得影响主流程，异常在内部吞掉并记日志。

        Args:
            level: 级别（error / warning）。
            code: 机器可读错误码。
            message: 简短说明（不含用户问题原文）。
            path: 请求路径。
            elapsed_ms: 请求耗时。
            request_id: 请求标识，与响应头 X-Request-Id 一致。
            detail: 异常类名或阶段说明，仅管理员可见。
            mode: 出错请求的执行模式。
        """
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO error_event"
                    " (ts, level, code, message, path, elapsed_ms, request_id, detail, mode)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _now(),
                        level,
                        code,
                        message[:500],
                        path,
                        int(elapsed_ms),
                        request_id,
                        detail[:300] if detail else None,
                        mode,
                    ),
                )
                self._prune(conn, "error_event")
        except Exception:
            # 日志落库失败不能连累回答
            logger.warning("failed to record error event", exc_info=True)

    def recent_errors(self, *, limit: int = 50, level: str | None = None) -> list[dict[str, Any]]:
        """查询最近的异常事件。

        Args:
            limit: 最多返回条数，内部收敛到 1~200。
            level: 只看某个级别；None 表示全部。

        Returns:
            事件字典列表，按时间倒序。
        """
        sql = (
            "SELECT id, ts, level, code, message, path, elapsed_ms, request_id, detail, mode"
            " FROM error_event"
        )
        params: list[Any] = []
        if level:
            sql += " WHERE level = ?"
            params.append(level)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows: Iterable[sqlite3.Row] = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # --- 问答记录 ---
    def record_qa(
        self,
        *,
        username: str,
        role: str,
        mode: str | None,
        route: str | None,
        status: str,
        intent: str | None,
        elapsed_ms: int,
        evidence_count: int,
        degraded: bool,
        cached: bool,
        question: str,
        answer: str,
    ) -> None:
        """写入一条问答记录，并只保留最近 500 条。

        存储失败不得影响主流程，异常在内部吞掉并记日志。

        Args:
            username: 提问账号。
            role: 账号角色。
            mode: 执行模式。
            route: 实际路由。
            status: 回答状态（ok / degraded / insufficient / error）。
            intent: 识别意图。
            elapsed_ms: 服务端耗时（毫秒）。
            evidence_count: 证据条数。
            degraded: 是否发生降级。
            cached: 是否命中缓存。
            question: 用户问题原文，写入前截断到 500 字符。
            answer: 回答正文，写入前截断到 2000 字符。
        """
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO qa_record"
                    " (ts, username, role, mode, route, status, intent, elapsed_ms,"
                    "  evidence_count, degraded, cached, question, answer, handled)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        _now(),
                        username,
                        role,
                        mode,
                        route,
                        status,
                        intent,
                        int(elapsed_ms),
                        int(evidence_count),
                        int(degraded),
                        int(cached),
                        question[:500],
                        answer[:2000],
                    ),
                )
                self._prune(conn, "qa_record")
        except Exception:
            logger.warning("failed to record qa", exc_info=True)

    def recent_qa(
        self,
        *,
        limit: int = 50,
        status: str | None = None,
        handled: bool | None = None,
    ) -> list[dict[str, Any]]:
        """查询最近的问答记录。

        Args:
            limit: 最多返回条数，内部收敛到 1~200。
            status: `poor` 表示依据不足或错误（status IN ('insufficient','error')）；
                其它非空值按状态精确过滤；None 表示全部。
            handled: True / False 过滤处理状态；None 表示全部。

        Returns:
            记录字典列表，按时间倒序。
        """
        sql = (
            "SELECT id, ts, username, role, mode, route, status, intent, elapsed_ms,"
            " evidence_count, degraded, cached, question, answer, handled FROM qa_record"
        )
        where: list[str] = []
        params: list[Any] = []
        if status == "poor":
            # 「答得不好」= 依据不足 + 机器故障，管理员优先看这两类
            where.append("status IN ('insufficient', 'error')")
        elif status:
            where.append("status = ?")
            params.append(status)
        if handled is not None:
            where.append("handled = ?")
            params.append(1 if handled else 0)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows: Iterable[sqlite3.Row] = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def set_qa_handled(self, record_id: int, handled: bool) -> bool:
        """标记一条问答记录是否已处理。

        Args:
            record_id: 记录主键。
            handled: 是否已处理。

        Returns:
            True 表示记录存在并已更新；False 表示记录不存在。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE qa_record SET handled = ? WHERE id = ?",
                (1 if handled else 0, int(record_id)),
            )
            return cursor.rowcount > 0

    def clear_qa(self) -> int:
        """清空全部问答记录。

        Returns:
            实际删除的行数。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM qa_record")
            return max(0, cursor.rowcount)

    def qa_count(self) -> int:
        """统计问答记录总数（管理页页脚展示用）。

        Returns:
            当前保留的记录条数。
        """
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM qa_record").fetchone()
        return int(row["total"]) if row else 0

    # --- 配置覆盖 ---
    def overrides(self) -> dict[str, str]:
        """读取全部配置覆盖项。

        Returns:
            key → 字符串值。
        """
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM app_setting").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_override(self, key: str, value: str) -> None:
        """写入或更新一个配置覆盖项。

        Args:
            key: 配置键。
            value: 字符串值。
        """
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO app_setting (key, value, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, _now()),
            )

    def delete_override(self, key: str) -> None:
        """删除一个配置覆盖项，回落到 `.env` 的值。

        Args:
            key: 配置键。
        """
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM app_setting WHERE key = ?", (key,))


def coerce_setting(key: str, raw: str) -> Any:
    """把覆盖值转成配置项期望的类型。

    Args:
        key: 配置键（必须在白名单内）。
        raw: 字符串值。

    Returns:
        转换后的值。

    Raises:
        ValueError: 键不在白名单或值无法转换。
    """
    target = EDITABLE_SETTINGS.get(key)
    if target is None:
        raise ValueError(f"setting not editable: {key}")
    if target is float:
        return float(raw)
    return int(raw)
