"""运维用例：重建向量库（后台线程 + 单实例保护 + 可观测进度）。

职责：
- 在后台线程执行摄入，立即向调用方返回启动状态。
- 用进程内状态 + 跨进程文件锁，避免重复重建。
- 记录成功/失败、进度、失败详情与上一次构建信息，供状态查询接口读取。
- 失败时通过错误上报回调写入管理员可见的异常日志。

主要定义：
- 数据类：ReindexState。
- 类：ReindexService。
- 函数：_manifest_path / _read_last_build。
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)

# 与 ingest 写入的位置保持一致；单独抽出来便于测试替换。
_MANIFEST_RELATIVE = "var/ingest_manifest.json"


def _manifest_path(settings: Settings) -> Path:
    """返回摄入 manifest 的路径。

    Args:
        settings: 运行配置。

    Returns:
        `var/ingest_manifest.json` 的绝对路径。
    """
    return settings.resolve(_MANIFEST_RELATIVE)


def _read_last_build(settings: Settings) -> dict[str, Any] | None:
    """读取上一次成功构建的产物信息。

    manifest 由 ingest 覆盖写入；缺失或损坏时返回 None，不能影响状态接口。

    Args:
        settings: 运行配置。

    Returns:
        含 created_at / files / chunks / elapsed_s / collection 的字典；不可用时 None。
    """
    try:
        data = json.loads(_manifest_path(settings).read_text(encoding="utf-8"))
        report = data.get("report") or {}
        files = report.get("files")
        if files is None:
            # 兼容旧 manifest：files 可能直接是文件名列表
            files = len(data.get("files") or [])
        return {
            "created_at": str(data.get("created_at") or ""),
            "files": int(files),
            "chunks": int(report.get("chunks") or 0),
            "elapsed_s": float(report.get("elapsed_s") or 0.0),
            "collection": str(data.get("collection") or ""),
        }
    except Exception:
        return None


def last_build(settings: Settings) -> dict[str, Any] | None:
    """返回上一次成功构建的产物信息（管理端概览用）。

    Args:
        settings: 运行配置。

    Returns:
        含 created_at / files / chunks / elapsed_s / collection 的字典；manifest 不可用时 None。
    """
    return _read_last_build(settings)


@dataclass
class ReindexState:
    """重建任务的当前状态。

    Attributes:
        running: 是否正在运行。
        started_at: 开始时间（Unix 秒）。
        finished_at: 结束时间（Unix 秒）。
        ok: 最近一次是否成功；未跑过为 None。
        report: 摄入报告字典。
        error: 失败原因的错误码或异常类名。
        error_detail: 失败详情（空语料时为中文说明；异常时只记类名，避免泄露内部信息）。
        progress: 向量化进度，含 done / total / phase。
    """

    running: bool = False
    started_at: float | None = None
    finished_at: float | None = None
    ok: bool | None = None
    report: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    error_detail: str | None = None
    progress: dict[str, Any] = field(
        default_factory=lambda: {"done": 0, "total": 0, "phase": "idle"}
    )


class ReindexService:
    """向量库重建服务。

    Attributes:
        _settings: 运行配置。
        _runner: 可注入的执行函数（测试用），None 时使用 ingest。
        _on_success: 成功后的回调。
        _error_reporter: 失败上报回调，签名兼容 AppStore.record_error。
        _lock: 保护状态与锁文件操作的互斥锁。
        _state: 当前状态。
        _lock_path: 跨进程锁文件路径。
    """

    def __init__(
        self,
        settings: Settings,
        runner: Callable[..., Any] | None = None,
        on_success: Callable[[], None] | None = None,
    ) -> None:
        """初始化服务。

        Args:
            settings: 运行配置。
            runner: 自定义执行函数，签名需兼容 ingest(settings, reset=True[, on_progress=...])。
            on_success: 重建成功后的回调（重载索引、清空缓存）；抛异常不影响状态记录。
        """
        self._settings = settings
        self._runner = runner
        self._on_success = on_success
        self._error_reporter: Callable[..., None] | None = None
        self._lock = threading.Lock()
        self._state = ReindexState()
        self._lock_path = settings.resolve("var/reindex.lock")

    def set_error_reporter(self, callback: Callable[..., None] | None) -> None:
        """注册失败上报回调。

        Args:
            callback: 接收 `level/code/message/path/detail` 关键字的回调，
                典型实现是 `AppStore.record_error`；None 表示取消上报。
        """
        self._error_reporter = callback

    def _acquire_file_lock(self) -> bool:
        """获取跨进程锁（存在则检查是否为残留锁）。

        Returns:
            True 表示获取成功。
        """
        try:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            # 上次进程异常退出可能留下锁文件；确认持有者已死后回收
            if self._is_stale_lock():
                self._release_file_lock()
                return self._acquire_file_lock()
            return False
        except OSError:
            return False

    def _is_stale_lock(self) -> bool:
        """判断锁文件是否为残留锁。

        Returns:
            True 表示锁文件可安全回收。
        """
        try:
            raw = self._lock_path.read_text(encoding="utf-8").strip()
            pid = int(raw)
        except Exception:
            return True
        try:
            import psutil

            return not psutil.pid_exists(pid)
        except Exception:
            # 没有 psutil 时按时间判断：超过 2 小时视为过期
            try:
                return time.time() - self._lock_path.stat().st_mtime > 7200
            except OSError:
                return True

    def _release_file_lock(self) -> None:
        """释放锁文件（不存在时忽略）。"""
        try:
            self._lock_path.unlink(missing_ok=True)
        except OSError:
            return

    @property
    def runner(self) -> Callable[..., Any]:
        """返回实际执行函数。

        Returns:
            注入的 runner；未注入时返回 ingest。
        """
        if self._runner is not None:
            return self._runner
        from contexts.medical_qa.infrastructure.ingest import ingest

        return ingest

    def start(self) -> dict[str, Any]:
        """启动一次重建（非阻塞）。

        Returns:
            启动状态字典；已在运行时返回 already_running，不重复启动。
        """
        with self._lock:
            if self._state.running:
                return {"status": "already_running", **self._snapshot()}
            if not self._acquire_file_lock():
                return {"status": "already_running", "detail": "another reindex process is running"}
            self._state = ReindexState(
                running=True,
                started_at=time.time(),
                progress={"done": 0, "total": 0, "phase": "starting"},
            )
            thread = threading.Thread(target=self._run, name="reindex", daemon=True)
            thread.start()
            return {"status": "started", **self._snapshot()}

    def _set_progress(self, done: int, total: int) -> None:
        """记录向量化进度（供状态接口轮询）。

        Args:
            done: 已处理的文本块数。
            total: 总文本块数。
        """
        with self._lock:
            self._state.progress = {
                "done": max(0, int(done)),
                "total": max(0, int(total)),
                "phase": "embedding",
            }

    def _invoke_runner(self) -> Any:
        """调用执行函数，兼容不接受 on_progress 的自定义 runner。

        Returns:
            摄入报告对象。

        Raises:
            Exception: 执行函数自身抛出的异常。
        """
        runner = self.runner
        try:
            parameters = inspect.signature(runner).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_progress = "on_progress" in parameters or any(
            item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
        )
        if accepts_progress:
            return runner(self._settings, reset=True, on_progress=self._set_progress)
        return runner(self._settings, reset=True)

    def _run(self) -> None:
        """后台线程主体：执行摄入并记录结果。"""
        try:
            report = self._invoke_runner()
            data = report.as_dict() if hasattr(report, "as_dict") else {}
            chunks = self._report_chunks(report, data)
            if chunks == 0:
                # 没有语料不是「重建成功」：它什么都没做，管理员必须看到
                self._finish_empty(data)
                return
            with self._lock:
                self._state.running = False
                self._state.ok = True
                self._state.finished_at = time.time()
                self._state.report = data
                self._state.progress = {**self._state.progress, "phase": "done"}
            self._after_success()
        except Exception as exc:
            # 状态里只记异常类型，避免把内部细节暴露给接口；完整信息进管理员异常日志
            logger.exception("reindex failed")
            detail = f"{type(exc).__name__}: {str(exc)[:200]}"
            with self._lock:
                self._state.running = False
                self._state.ok = False
                self._state.finished_at = time.time()
                self._state.error = type(exc).__name__
                self._state.error_detail = type(exc).__name__
                self._state.progress = {**self._state.progress, "phase": "failed"}
            self._report_error(
                code="reindex_failed",
                message=type(exc).__name__,
                detail=detail,
            )
        finally:
            self._release_file_lock()

    def _finish_empty(self, data: dict[str, Any]) -> None:
        """把「没有可解析语料」记为失败，而不是成功。

        Args:
            data: 摄入报告的字典形式。
        """
        message = "data/ 下没有可解析的 PDF，未做改动"
        with self._lock:
            self._state.running = False
            self._state.ok = False
            self._state.finished_at = time.time()
            self._state.report = data
            self._state.error = "empty_corpus"
            self._state.error_detail = message
            self._state.progress = {**self._state.progress, "phase": "failed"}
        self._report_error(code="reindex_failed", message="empty_corpus", detail=message)

    @staticmethod
    def _report_chunks(report: Any, data: dict[str, Any]) -> int | None:
        """从摄入报告中取文本块数。

        Args:
            report: 摄入报告对象。
            data: 报告的字典形式。

        Returns:
            文本块数；报告未提供时为 None（不能当成 0 误判空语料）。
        """
        value = getattr(report, "chunks", None)
        if value is None:
            value = data.get("chunks")
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _report_error(self, *, code: str, message: str, detail: str) -> None:
        """把失败写入管理员异常日志。

        Args:
            code: 机器可读错误码。
            message: 简短说明。
            detail: 排查详情。
        """
        if self._error_reporter is None:
            return
        try:
            self._error_reporter(
                level="error",
                code=code,
                message=message,
                path="reindex",
                detail=detail,
            )
        except Exception:
            # 上报失败只记日志，不能掩盖重建本身的结果
            logger.warning("reindex error reporter failed", exc_info=True)

    def _after_success(self) -> None:
        """重建成功后的回调：重载索引、清空回答缓存，避免旧数据继续命中。

        回调失败只记日志——重建本身已经成功，不能因为附属步骤出错就把它标成失败。
        """
        if self._on_success is None:
            return
        try:
            self._on_success()
            logger.info("reindex finished, index reloaded and answer cache cleared")
        except Exception:
            logger.warning("reindex post-success hook failed", exc_info=True)

    def _snapshot(self) -> dict[str, Any]:
        """返回状态快照；调用方必须已持有 self._lock。"""
        state = self._state
        return {
            "running": state.running,
            "ok": state.ok,
            "started_at": state.started_at,
            "finished_at": state.finished_at,
            "error": state.error,
            "error_detail": state.error_detail,
            "progress": dict(state.progress),
            "report": state.report,
            "last_build": _read_last_build(self._settings),
        }

    def status(self) -> dict[str, Any]:
        """查询当前状态。

        Returns:
            状态快照字典，含进度、失败详情与上一次构建信息。
        """
        with self._lock:
            return self._snapshot()
