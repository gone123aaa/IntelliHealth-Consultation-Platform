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

import json
import logging
import sqlite3
import threading
import uuid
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

CREATE TABLE IF NOT EXISTS conversation (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    -- 会话的检索方式：由首问决定，之后不许再变（老库这一列为 NULL，读取时按首条消息现算）
    mode TEXT
);
CREATE INDEX IF NOT EXISTS idx_conversation_user ON conversation(username, updated_at DESC);

CREATE TABLE IF NOT EXISTS message (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    status TEXT,
    resolved_question TEXT,
    evidence_json TEXT,
    notes_json TEXT,
    trace_json TEXT,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    graph_path TEXT,
    gate TEXT,
    cypher TEXT
);
CREATE INDEX IF NOT EXISTS idx_message_thread ON message(conversation_id, mode, id);
"""

# 会话的检索方式：新库直接读 `conversation.mode`；老库该列为 NULL，按首条消息现算。
# 「首条」而非「最后一条」——会话锁定的是它一开始被问的那个模式。
_CONVERSATION_MODE_SQL = (
    "COALESCE(c.mode,"
    " (SELECT m.mode FROM message m WHERE m.conversation_id = c.id ORDER BY m.id ASC LIMIT 1))"
)

# 允许在线修改的配置项白名单：这些值在每次请求时被读取，改完即生效。
EDITABLE_SETTINGS: dict[str, type] = {
    "agent_timeout_s": float,
    "agent_max_steps": int,
    "hybrid_doc_top_k": int,
    "retrieval_min_score": float,
    # 图谱资格门槛：0 关 / 1 影子 / 2 开。灰度期允许在线切换。
    "graph_recall_gate": int,
}


def _now() -> str:
    """返回 UTC 时间戳字符串。

    Returns:
        `YYYY-MM-DDTHH:MM:SSZ` 形式的时间。
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _message_row(row: sqlite3.Row) -> dict[str, Any]:
    """把消息行转成字典，并把两个 JSON 列还原成结构。

    Args:
        row: 查询到的一行。

    Returns:
        含 evidence / notes 列表的字典。
    """

    def loads(raw: str | None) -> Any:
        if not raw:
            return []
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []

    data = dict(row)
    data["evidence"] = loads(data.pop("evidence_json", None))
    data["notes"] = loads(data.pop("notes_json", None))
    data["agent_trace"] = loads(data.pop("trace_json", None))
    return data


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
        qa_additions = {"graph_path": "TEXT", "gate": "TEXT"}
        # 消息也要能回显图谱轨迹与生成的查询：老库靠这里补列
        message_additions = {"graph_path": "TEXT", "gate": "TEXT", "cypher": "TEXT"}
        # 会话的检索方式：只补列，不回填。老会话留 NULL，读取时按首条消息现算
        conversation_additions = {"mode": "TEXT"}
        with self._lock, self._connect() as conn:
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(error_event)")}
            for column, ddl in additions.items():
                if column not in existing:
                    # 列名与类型都是本模块的常量，不来自外部输入
                    conn.execute(f"ALTER TABLE error_event ADD COLUMN {column} {ddl}")
            # 问答记录同样要能补列：图谱路径与资格判定是后加的观测字段
            qa_existing = {row["name"] for row in conn.execute("PRAGMA table_info(qa_record)")}
            for column, ddl in qa_additions.items():
                if column not in qa_existing:
                    conn.execute(f"ALTER TABLE qa_record ADD COLUMN {column} {ddl}")
            msg_existing = {row["name"] for row in conn.execute("PRAGMA table_info(message)")}
            for column, ddl in message_additions.items():
                if column not in msg_existing:
                    conn.execute(f"ALTER TABLE message ADD COLUMN {column} {ddl}")
            conv_existing = {row["name"] for row in conn.execute("PRAGMA table_info(conversation)")}
            for column, ddl in conversation_additions.items():
                if column not in conv_existing:
                    conn.execute(f"ALTER TABLE conversation ADD COLUMN {column} {ddl}")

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
        graph_path: str | None = None,
        gate: str | None = None,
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
            graph_path: 图谱回答走的路（template / nl2cypher / none）。
            gate: 图谱资格判定结论（灰度期含 shadow: 前缀）。
        """
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO qa_record"
                    " (ts, username, role, mode, route, status, intent, elapsed_ms,"
                    "  evidence_count, degraded, cached, question, answer, handled,"
                    "  graph_path, gate)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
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
                        graph_path,
                        gate,
                    ),
                )
                self._prune(conn, "qa_record")
        except Exception:
            logger.warning("failed to record qa", exc_info=True)

    def recent_qa(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        handled: bool | None = None,
        graph_path: str | None = None,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """查询最近的问答记录（可分页）。

        Args:
            limit: 每页条数，内部收敛到 1~200。
            offset: 跳过多少条，分页用；负数按 0 处理。
            status: `poor` 表示依据不足或错误（status IN ('insufficient','error')）；
                其它非空值按状态精确过滤；None 表示全部。
            handled: True / False 过滤处理状态；None 表示全部。
            graph_path: 按图谱路径精确过滤（template / nl2cypher / none）；
                None 表示全部。改造前的旧记录该列为 NULL，不会被这三种值命中。
            mode: 按回答模式精确过滤（rag / graph / hybrid / agent）；None 表示全部。

        Returns:
            记录字典列表，按时间倒序。
        """
        sql = (
            "SELECT id, ts, username, role, mode, route, status, intent, elapsed_ms,"
            " evidence_count, degraded, cached, question, answer, handled,"
            " graph_path, gate FROM qa_record"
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
        if graph_path:
            where.append("graph_path = ?")
            params.append(graph_path)
        if mode:
            where.append("mode = ?")
            params.append(mode)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.append(max(1, min(int(limit), 200)))
        params.append(max(0, int(offset)))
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

    def qa_count(
        self,
        *,
        status: str | None = None,
        handled: bool | None = None,
        graph_path: str | None = None,
        mode: str | None = None,
    ) -> int:
        """统计问答记录总数（分页与管理页页脚展示用）。

        Args:
            status: 与 `recent_qa` 同义：`poor` 表示依据不足或错误，其它值精确匹配。
            handled: 是否已处理；None 表示全部。
            graph_path: 按图谱路径过滤（template / nl2cypher / none）。
            mode: 按回答模式过滤（rag / graph / hybrid / agent）。

        Returns:
            符合条件的记录条数。
        """
        sql = "SELECT COUNT(*) AS total FROM qa_record"
        where: list[str] = []
        params: list[Any] = []
        if status == "poor":
            where.append("status IN ('insufficient', 'error')")
        elif status:
            where.append("status = ?")
            params.append(status)
        if handled is not None:
            where.append("handled = ?")
            params.append(1 if handled else 0)
        if graph_path:
            where.append("graph_path = ?")
            params.append(graph_path)
        if mode:
            where.append("mode = ?")
            params.append(mode)
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return int(row["total"]) if row else 0

    # --- 会话 ---
    def create_conversation(
        self,
        *,
        username: str,
        title: str,
        max_per_user: int,
        mode: str | None = None,
    ) -> dict[str, Any] | None:
        """新建一个会话。

        超过每人上限时，先回收最旧的「空会话」；仍然超限则拒绝。

        Args:
            username: 归属人。
            title: 标题（首问前若干字）。
            max_per_user: 每人会话数上限。
            mode: 会话的检索方式；为空表示尚未确定（等首问锁定）。

        Returns:
            会话字典；超过上限且没有空会话可回收时返回 None。
        """
        with self._lock, self._connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM conversation WHERE username = ?", (username,)
            ).fetchone()[0]
            if count >= max_per_user:
                conn.execute(
                    "DELETE FROM conversation WHERE id IN ("
                    "SELECT id FROM conversation WHERE username = ? AND message_count = 0"
                    " ORDER BY updated_at ASC, rowid ASC LIMIT ?)",
                    (username, count - max_per_user + 1),
                )
                count = conn.execute(
                    "SELECT COUNT(*) FROM conversation WHERE username = ?", (username,)
                ).fetchone()[0]
                if count >= max_per_user:
                    return None
            conv_id = uuid.uuid4().hex[:8]
            now = _now()
            conn.execute(
                "INSERT INTO conversation (id, username, title, created_at, updated_at, message_count, mode)"
                " VALUES (?, ?, ?, ?, ?, 0, ?)",
                (conv_id, username, title[:40], now, now, mode),
            )
        return {
            "id": conv_id,
            "title": title[:40],
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "mode": mode,
        }

    def set_conversation_mode(self, conversation_id: str, username: str, mode: str) -> bool:
        """给「还没有消息」的会话锁定检索方式。

        Args:
            conversation_id: 会话 id。
            username: 归属人。
            mode: 要锁定的模式。

        Returns:
            True 表示写入成功且该会话此前没有模式。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversation SET mode = ? WHERE id = ? AND username = ? AND mode IS NULL",
                (mode, conversation_id, username),
            )
            return cursor.rowcount > 0

    def list_conversations(self, username: str, *, limit: int = 50) -> list[dict[str, Any]]:
        """列出某人的会话，按最近更新倒序。

        Args:
            username: 归属人。
            limit: 最多返回条数。

        Returns:
            会话字典列表；`mode` 对老会话按首条消息现算。
        """
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT c.id, c.title, c.created_at, c.updated_at, c.message_count,"
                f" {_CONVERSATION_MODE_SQL} AS mode"
                " FROM conversation c WHERE c.username = ?"
                " ORDER BY c.updated_at DESC, c.id DESC LIMIT ?",
                (username, max(1, min(int(limit), 100))),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str, username: str) -> dict[str, Any] | None:
        """按 id 取会话，并校验归属。

        Args:
            conversation_id: 会话 id。
            username: 归属人（必须匹配）。

        Returns:
            会话字典；不存在或不属于该用户时返回 None。`mode` 对老会话按首条消息现算。
        """
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT c.id, c.title, c.created_at, c.updated_at, c.message_count,"
                f" {_CONVERSATION_MODE_SQL} AS mode"
                " FROM conversation c WHERE c.id = ? AND c.username = ?",
                (conversation_id, username),
            ).fetchone()
        return dict(row) if row else None

    def rename_conversation(self, conversation_id: str, username: str, title: str) -> bool:
        """重命名会话。

        Args:
            conversation_id: 会话 id。
            username: 归属人。
            title: 新标题。

        Returns:
            True 表示改成功（会话存在且属于该用户）。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversation SET title = ?, updated_at = ? WHERE id = ? AND username = ?",
                (title[:40], _now(), conversation_id, username),
            )
            return cursor.rowcount > 0

    def clear_conversations(self, username: str) -> int:
        """清空某人全部会话及其消息。

        Args:
            username: 归属人。

        Returns:
            被删除的会话条数。
        """
        with self._lock, self._connect() as conn:
            ids = [
                row["id"]
                for row in conn.execute("SELECT id FROM conversation WHERE username = ?", (username,))
            ]
            if not ids:
                return 0
            conn.executemany("DELETE FROM message WHERE conversation_id = ?", [(item,) for item in ids])
            conn.execute("DELETE FROM conversation WHERE username = ?", (username,))
        return len(ids)

    def delete_conversation(self, conversation_id: str, username: str) -> bool:
        """删除会话及其全部消息。

        Args:
            conversation_id: 会话 id。
            username: 归属人。

        Returns:
            True 表示删除了会话。
        """
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversation WHERE id = ? AND username = ?",
                (conversation_id, username),
            )
            if cursor.rowcount == 0:
                return False
            conn.execute("DELETE FROM message WHERE conversation_id = ?", (conversation_id,))
        return True

    def list_messages(self, conversation_id: str, *, mode: str | None = None) -> list[dict[str, Any]]:
        """取会话消息；`mode` 非空时只取该模式的那条线程。

        Args:
            conversation_id: 会话 id。
            mode: 模式过滤；None 表示全部。

        Returns:
            消息字典列表，按写入顺序。证据与说明从 JSON 还原。
        """
        sql = (
            "SELECT id, conversation_id, mode, role, text, status, resolved_question,"
            " evidence_json, notes_json, trace_json, elapsed_ms, created_at,"
            " graph_path, gate, cypher"
            " FROM message WHERE conversation_id = ?"
        )
        params: list[Any] = [conversation_id]
        if mode:
            sql += " AND mode = ?"
            params.append(mode)
        sql += " ORDER BY id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_message_row(row) for row in rows]

    def append_message(
        self,
        *,
        conversation_id: str,
        mode: str,
        role: str,
        text: str,
        max_messages: int,
        status: str | None = None,
        resolved_question: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        notes: list[str] | None = None,
        trace: list[dict[str, Any]] | None = None,
        elapsed_ms: int = 0,
        graph_path: str | None = None,
        gate: str | None = None,
        cypher: str | None = None,
    ) -> int | None:
        """追加一条消息，并同步会话的计数与更新时间。

        Args:
            conversation_id: 会话 id。
            mode: 该轮使用的模式。
            role: user / assistant。
            text: 正文。
            max_messages: 单会话消息上限。
            status: 业务状态（assistant 行）。
            resolved_question: 改写后的问题（有上文时）。
            evidence: 证据列表（assistant 行）。
            notes: 说明列表。
            trace: 工具调用轨迹（agent 模式）。
            elapsed_ms: 服务端耗时。
            graph_path: 图谱走的路（template / nl2cypher / none）。
            gate: 资格判定结论。
            cypher: 实际执行的生成式查询（最多 500 字）。

        Returns:
            新消息 id；会话不存在或已满时返回 None。
        """
        payload = {
            "conversation_id": conversation_id,
            "mode": mode,
            "role": role,
            "text": text[:4000],
            "status": status,
            "resolved": resolved_question[:500] if resolved_question else None,
            "evidence": json.dumps(evidence, ensure_ascii=False) if evidence else None,
            "notes": json.dumps(notes, ensure_ascii=False) if notes else None,
            "trace": json.dumps(trace, ensure_ascii=False) if trace else None,
            "elapsed": int(elapsed_ms),
            "graph_path": graph_path,
            "gate": gate,
            "cypher": cypher[:500] if cypher else None,
        }
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT message_count FROM conversation WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None or int(row["message_count"]) >= max_messages:
                return None
            now = _now()
            cursor = conn.execute(
                "INSERT INTO message (conversation_id, mode, role, text, status,"
                " resolved_question, evidence_json, notes_json, trace_json, elapsed_ms, created_at,"
                " graph_path, gate, cypher)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    payload["conversation_id"],
                    payload["mode"],
                    payload["role"],
                    payload["text"],
                    payload["status"],
                    payload["resolved"],
                    payload["evidence"],
                    payload["notes"],
                    payload["trace"],
                    payload["elapsed"],
                    now,
                    payload["graph_path"],
                    payload["gate"],
                    payload["cypher"],
                ),
            )
            conn.execute(
                "UPDATE conversation SET message_count = message_count + 1, updated_at = ?"
                " WHERE id = ?",
                (now, conversation_id),
            )
            return int(cursor.lastrowid or 0)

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
