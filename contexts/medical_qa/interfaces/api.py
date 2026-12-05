"""FastAPI 应用工厂：路由、异常处理与依赖装配。

职责：
- 暴露 /、/health、/v1/chat、/v1/admin/* 与自动文档。
- 统一错误响应（校验、404/405、其他 HTTPException、未捕获异常），不泄露内部信息。
- 为每个请求生成 8 位请求 id，写入异常日志并回传 X-Request-Id。
- 通过容器注入依赖，测试可整体替换。

主要定义：
- 函数：create_app。
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from contexts.medical_qa.application.reindex import last_build
from contexts.medical_qa.domain.model import AnswerStatus, EvidenceKind
from contexts.medical_qa.infrastructure.app_store import EDITABLE_SETTINGS, AppStore, coerce_setting
from contexts.medical_qa.infrastructure.health import HealthReport
from contexts.medical_qa.interfaces.auth import AuthService, Session
from contexts.medical_qa.interfaces.container import Container, build_container
from contexts.medical_qa.interfaces.schema import (
    ChatMeta,
    ChatRequest,
    ChatResponse,
    ComponentHealth,
    ConfigItem,
    ConfigPatch,
    ConfigResponse,
    ConversationClearResult,
    ConversationCreate,
    ConversationDetail,
    ConversationItem,
    ConversationListResponse,
    ConversationMessage,
    ConversationRename,
    CorpusResponse,
    DocumentItem,
    DocumentListResponse,
    DocumentUploadResponse,
    ErrorBody,
    ErrorEventItem,
    ErrorListResponse,
    ErrorResponse,
    EvidenceItem,
    HealthResponse,
    LoginRequest,
    QaRecordItem,
    QaRecordListResponse,
    QaRecordPatch,
    QaRecordSummary,
    ServiceInfo,
    SessionResponse,
    TraceItem,
)

logger = logging.getLogger(__name__)

# 上传只收 PDF：入库脚本只扫 *.pdf，收别的格式等于收一个永远不会被处理的东西
_UPLOAD_SUFFIX = ".pdf"
_UPLOAD_MAX_BYTES = 20 * 1024 * 1024
# 文件名里不能出现的字符：路径分隔符与 Windows 保留字符
_BAD_NAME_CHARS = set('<>:"|?*\\/')


def _safe_upload_name(raw: str) -> str | None:
    """把上传头里的文件名收敛成一个安全的 basename。

    头里的中文名按 URL 编码传来，这里解码；任何路径成分（`/`、`..`、盘符）都被剥掉，
    只留最后一节。名字不合法或不是 PDF 时返回 None，由调用方回 400。

    Args:
        raw: 请求头 `X-Filename` 的原始值（可能经过 URL 编码）。

    Returns:
        安全的文件名；不合法时 None。
    """
    name = unquote(raw or "").strip()
    # 只接受文件名本身：带路径成分的一律拒绝，不做"剥掉目录"的宽容处理
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        return None
    if not name.lower().endswith(_UPLOAD_SUFFIX):
        return None
    if any(char in _BAD_NAME_CHARS for char in name):
        return None
    return name


def _file_sha256(path: Path) -> str:
    """算文件的 sha256（分块读，避免整篇读进内存）。

    Args:
        path: 文件路径。

    Returns:
        十六进制摘要。
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _document_items(directory: Path) -> list[DocumentItem]:
    """列出上传目录里的 PDF，按修改时间倒序。

    Args:
        directory: 上传目录；不存在时返回空列表。

    Returns:
        `DocumentItem` 列表。
    """
    if not directory.is_dir():
        return []
    items: list[DocumentItem] = []
    for path in directory.glob(f"*{_UPLOAD_SUFFIX}"):
        try:
            stat = path.stat()
            items.append(
                DocumentItem(
                    name=path.name,
                    size=stat.st_size,
                    modified_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                    .replace(microsecond=0)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    sha256=_file_sha256(path),
                )
            )
        except OSError:
            continue
    items.sort(key=lambda item: item.modified_at, reverse=True)
    return items


# 门槛「真正拦下」的原因。`shadow:` 前缀是灰度期只记录、不拦截，不算拦下；
# `intent_anchor` / `multi_anchor` 是放行的理由，也不该计入。
_BLOCKED_GATE_REASONS = frozenset({"no_graph_intent", "no_anchor", "result_not_anchored"})


def _is_gate_blocked(gate: str | None) -> bool:
    """判断一条记录的 gate 是不是"真的被门槛拦下"。

    Args:
        gate: 记录里的 gate 值，可能带 `shadow:` 前缀。

    Returns:
        True 表示被拦下；影子记录、放行理由与空值都返回 False。
    """
    if not gate or gate.startswith("shadow:"):
        return False
    return gate in _BLOCKED_GATE_REASONS


def _title_from(question: str) -> str:
    """用首问生成会话标题。

    Args:
        question: 用户第一句问题。

    Returns:
        最多 18 字的标题；空问题时给默认标题。
    """
    text = " ".join((question or "").split())
    if not text:
        return "新对话"
    return text[:18] + "…" if len(text) > 18 else text


def _thread_history(
    store: AppStore,
    conversation_id: str,
    mode: str,
    *,
    limit: int = 6,
) -> tuple[tuple[str, str], ...]:
    """取某条线程最近的若干条消息作为对话上文。

    Args:
        store: 应用存储。
        conversation_id: 会话 id。
        mode: 模式（每个模式一条独立线程）。
        limit: 最多取几条消息（一问一答算两条）。

    Returns:
        `(role, text)` 元组，按时间正序。
    """
    messages = store.list_messages(conversation_id, mode=mode)
    return tuple((row["role"], row["text"]) for row in messages[-limit:])


def _last_cypher(store: AppStore, conversation_id: str, mode: str) -> str | None:
    """取上一条助手消息执行过的语句。

    用途：用户说「再列 30 个」时，服务端要有东西可翻页。语句里存的是 `$name`
    占位符，参数没有落库，由服务层用上一轮问句重新链接恢复。

    Args:
        store: 应用存储。
        conversation_id: 会话 id。
        mode: 模式（每个模式一条独立线程）。

    Returns:
        语句文本；没有可复用语句时返回 None。
    """
    try:
        messages = store.list_messages(conversation_id, mode=mode)
    except Exception:
        logger.warning("failed to load previous cypher", exc_info=True)
        return None
    for row in reversed(messages):
        if row["role"] == "assistant":
            return row["cypher"] or None
        if row["role"] == "user":
            break
    return None


def create_app(container: Container | None = None) -> FastAPI:
    """创建并配置 FastAPI 应用。

    Args:
        container: 依赖容器；None 时使用 build_container() 组装生产依赖。

    Returns:
        配置完成的 FastAPI 实例。
    """
    container = container or build_container()
    settings = container.settings
    store = AppStore(settings.app_db)
    auth = AuthService(settings)
    # 重建失败要进管理员异常日志：在接口层把存储回调接到服务上，避免应用层依赖 sqlite
    if container.reindex is not None:
        reporter = getattr(container.reindex, "set_error_reporter", None)
        if callable(reporter):
            reporter(store.record_error)

    # 启动时叠加数据库里的配置覆盖（白名单内的项）
    if container.apply_settings is not None:
        typed: dict[str, float | int] = {}
        for key, raw in store.overrides().items():
            try:
                typed[key] = coerce_setting(key, raw)
            except (ValueError, TypeError):
                logger.warning("ignoring invalid stored override: %s", key)
        if typed:
            container.apply_settings(typed)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """启动时在后台线程做预热，不阻塞端口就绪。"""
        warm = getattr(container, "warmup", None)
        if warm is not None:
            threading.Thread(target=warm, name="warmup", daemon=True).start()
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="面向大健康咨询场景的智能问答服务（图谱 + 文献检索 + 可靠性护栏）。",
        lifespan=lifespan,
    )
    app.state.container = container

    def current_user(request: Request) -> Session:
        """从 Cookie 还原会话。

        Args:
            request: 当前请求。

        Returns:
            已认证会话。

        Raises:
            HTTPException: 未登录或令牌失效时返回 401。
        """
        session = auth.session(request.cookies.get(settings.auth_cookie_name))
        if session is None:
            raise HTTPException(status_code=401, detail="unauthenticated")
        return session

    def admin_user(user: Session = Depends(current_user)) -> Session:
        """要求管理员角色。

        Args:
            user: 当前会话。

        Returns:
            管理员会话。

        Raises:
            HTTPException: 角色不是管理员时返回 403。
        """
        if not user.is_admin:
            raise HTTPException(status_code=403, detail="forbidden")
        return user

    def _set_session_cookie(response: Response, token: str) -> None:
        """把令牌写入 HttpOnly Cookie。

        Args:
            response: 待写入的响应。
            token: 会话令牌。
        """
        response.set_cookie(
            key=settings.auth_cookie_name,
            value=token,
            max_age=settings.auth_token_ttl_s,
            httponly=True,
            samesite="lax",
            secure=settings.auth_cookie_secure,
            path="/",
        )

    @app.post("/v1/auth/login", response_model=SessionResponse, tags=["auth"])
    def login(payload: LoginRequest, response: Response):
        """登录并种下会话 Cookie。"""
        if not auth.configured:
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(
                    error=ErrorBody(code="auth_not_configured", message="登录未配置，请联系管理员。")
                ).model_dump(),
            )
        token = auth.login(payload.username, payload.password)
        if token is None:
            return JSONResponse(
                status_code=401,
                content=ErrorResponse(
                    error=ErrorBody(code="bad_credentials", message="账号或密码不正确。")
                ).model_dump(),
            )
        _set_session_cookie(response, token)
        session = auth.session(token)
        assert session is not None  # 刚签发的令牌必然可解析
        return SessionResponse(username=session.username, role=session.role, role_label=session.role_label)

    @app.post("/v1/auth/logout", tags=["auth"])
    def logout(response: Response) -> dict:
        """退出登录：清除会话 Cookie。"""
        response.delete_cookie(settings.auth_cookie_name, path="/")
        return {"ok": True}

    @app.get("/v1/auth/me", response_model=SessionResponse, tags=["auth"])
    def me(user: Session = Depends(current_user)) -> SessionResponse:
        """返回当前登录用户。"""
        return SessionResponse(username=user.username, role=user.role, role_label=user.role_label)


    # --- 会话 ---
    @app.post("/v1/conversations", response_model=ConversationItem, status_code=201, tags=["conversation"])
    def create_conversation(
        payload: ConversationCreate,
        user: Session = Depends(current_user),
    ) -> ConversationItem:
        """新建会话。

        Raises:
            HTTPException: 超过每人会话上限且没有空会话可回收时返回 409。
        """
        conversation = store.create_conversation(
            username=user.username,
            title=payload.title.strip() or "新对话",
            max_per_user=settings.conversation_max_per_user,
        )
        if conversation is None:
            raise HTTPException(status_code=409, detail="too_many_conversations")
        return ConversationItem(**conversation)

    @app.get("/v1/conversations", response_model=ConversationListResponse, tags=["conversation"])
    def list_conversations(user: Session = Depends(current_user)) -> ConversationListResponse:
        """列出当前账号的会话（按最近更新倒序）。"""
        return ConversationListResponse(
            items=[ConversationItem(**row) for row in store.list_conversations(user.username)]
        )

    @app.get(
        "/v1/conversations/{conversation_id}",
        response_model=ConversationDetail,
        tags=["conversation"],
    )
    def conversation_detail(
        conversation_id: str,
        user: Session = Depends(current_user),
    ) -> ConversationDetail:
        """取会话详情，含全部模式线程的消息。"""
        conversation = store.get_conversation(conversation_id, user.username)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation_not_found")
        messages = [
            ConversationMessage(
                id=row["id"],
                mode=row["mode"],
                role=row["role"],
                text=row["text"],
                status=row.get("status"),
                resolved_question=row.get("resolved_question"),
                evidence=[EvidenceItem(**item) for item in (row.get("evidence") or [])],
                notes=list(row.get("notes") or []),
                agent_trace=[TraceItem(**item) for item in (row.get("agent_trace") or [])],
                elapsed_ms=int(row.get("elapsed_ms") or 0),
                created_at=row["created_at"],
                graph_path=row.get("graph_path"),
                gate=row.get("gate"),
                cypher=row.get("cypher"),
            )
            for row in store.list_messages(conversation_id)
        ]
        return ConversationDetail(**conversation, messages=messages)

    @app.patch(
        "/v1/conversations/{conversation_id}",
        response_model=ConversationItem,
        tags=["conversation"],
    )
    def rename_conversation(
        conversation_id: str,
        payload: ConversationRename,
        user: Session = Depends(current_user),
    ) -> ConversationItem:
        """重命名会话。"""
        if not store.rename_conversation(conversation_id, user.username, payload.title):
            raise HTTPException(status_code=404, detail="conversation_not_found")
        conversation = store.get_conversation(conversation_id, user.username)
        if conversation is None:  # 刚改成功又被删：按不存在处理
            raise HTTPException(status_code=404, detail="conversation_not_found")
        return ConversationItem(**conversation)

    @app.delete("/v1/conversations", response_model=ConversationClearResult, tags=["conversation"])
    def clear_conversations(user: Session = Depends(current_user)) -> ConversationClearResult:
        """清空当前账号的全部会话及其消息。

        Returns:
            删除的会话条数；`qa_record`（管理员问答记录）不受影响。
        """
        return ConversationClearResult(deleted=store.clear_conversations(user.username))

    @app.delete("/v1/conversations/{conversation_id}", status_code=204, tags=["conversation"])
    def delete_conversation(
        conversation_id: str,
        user: Session = Depends(current_user),
    ) -> Response:
        """删除会话及其消息。"""
        if not store.delete_conversation(conversation_id, user.username):
            raise HTTPException(status_code=404, detail="conversation_not_found")
        return Response(status_code=204)

    @app.get("/", response_model=ServiceInfo, tags=["meta"])
    def service_info() -> ServiceInfo:
        """返回服务元信息。"""
        return ServiceInfo(
            name=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            docs_url="/docs",
        )

    def _health_response(report: HealthReport) -> HealthResponse:
        """把健康报告映射为响应模型。

        Args:
            report: 健康检查器产出的报告。

        Returns:
            可直接序列化的 HealthResponse。
        """
        return HealthResponse(
            status=report.status,
            ready=report.ready,
            version=report.version or settings.app_version,
            components={
                name: ComponentHealth(**detail)
                for name, detail in report.components.items()
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        """返回依赖健康检查结果（浅检，内部缓存 5 秒）。"""
        return _health_response(container.health.check())

    @app.post("/v1/chat", response_model=ChatResponse, tags=["qa"])
    def chat(
        payload: ChatRequest,
        request: Request,
        user: Session = Depends(current_user),
    ) -> ChatResponse:
        """处理一次自然语言问答。

        Args:
            payload: 含 question 与可选 mode 的请求体。
            request: 当前请求（取 request_id）。
            user: 当前登录用户（未登录会被 401 拦下）。

        Returns:
            统一的问答响应；业务失败通过 status 字段表达。

        Raises:
            HTTPException: 管理员调用返回 403；问答服务未装配时返回 503。
        """
        if user.is_admin:
            # 管理员只用运维界面，不提供问答入口，避免把两类角色混在一起
            raise HTTPException(status_code=403, detail="admin_no_chat")
        qa = container.qa
        if qa is None:
            raise HTTPException(status_code=503, detail="qa service not ready")

        conversation = None
        if payload.conversation_id:
            conversation = store.get_conversation(payload.conversation_id, user.username)
            if conversation is None:
                raise HTTPException(status_code=404, detail="conversation_not_found")
            # 一个会话只有一种检索方式：由首问锁定，之后换模式提问必须新建会话
            if conversation["mode"] is None and conversation["message_count"] == 0:
                store.set_conversation_mode(conversation["id"], user.username, payload.mode)
                conversation["mode"] = payload.mode
            elif conversation["mode"] != payload.mode:
                raise HTTPException(status_code=409, detail="conversation_mode_mismatch")
        else:
            # 兼容旧调用：不带会话 id 就开一个新会话，单轮行为与之前一致
            conversation = store.create_conversation(
                username=user.username,
                title=_title_from(payload.question),
                max_per_user=settings.conversation_max_per_user,
                mode=payload.mode,
            )
            if conversation is None:
                raise HTTPException(status_code=409, detail="too_many_conversations")
        if conversation["message_count"] + 2 > settings.conversation_max_messages:
            raise HTTPException(status_code=409, detail="conversation_full")

        history = _thread_history(store, conversation["id"], payload.mode)
        answer = qa.answer(
            payload.question,
            payload.mode,
            history=history,
            previous_cypher=_last_cypher(store, conversation["id"], payload.mode),
        )
        request_id = getattr(request.state, "request_id", None)
        # 问答记录用于发现「答不了」的问题：任何状态都要留档，且不能影响本次响应
        try:
            store.record_qa(
                username=user.username,
                role=user.role,
                mode=answer.mode,
                route=answer.route.value if answer.route else None,
                status=answer.status.value,
                intent=answer.intent,
                elapsed_ms=answer.elapsed_ms,
                evidence_count=len(answer.evidence),
                degraded=answer.degraded,
                cached=answer.cached,
                question=payload.question,
                answer=answer.text,
                graph_path=answer.graph_path,
                gate=answer.gate,
            )
        except Exception:
            logger.warning("failed to record qa", exc_info=True)
        # 只记录「机器故障导致的失败」，不记录依据不足（那是正常的业务结论）。
        # 护栏拦下的内容（UNSAFE）记 warning：它不是系统故障，但属于安全信号，要留痕。
        if answer.status is AnswerStatus.ERROR:
            code = answer.intent or "answer_error"
            store.record_error(
                level="warning" if code == "UNSAFE" else "error",
                code=code,
                message=answer.text[:120],
                path="/v1/chat",
                elapsed_ms=answer.elapsed_ms,
                request_id=request_id,
                mode=answer.mode,
                detail="/".join(answer.notes)[:300] if answer.notes else None,
            )
        evidence_items = [
            EvidenceItem(
                kind=item.kind.value,
                title=item.title,
                detail=item.detail,
                source=item.source,
                # stage 由证据类型派生：图谱证据来自 graph 路，文献证据来自 rag 路
                stage="graph" if item.kind is EvidenceKind.GRAPH else "rag",
            )
            for item in answer.evidence
        ]

        # 写会话：先落用户问题，再落回答；写失败不影响本次响应
        message_id: int | None = None
        try:
            store.append_message(
                conversation_id=conversation["id"],
                mode=answer.mode or payload.mode,
                role="user",
                text=payload.question,
                max_messages=settings.conversation_max_messages,
            )
            message_id = store.append_message(
                conversation_id=conversation["id"],
                mode=answer.mode or payload.mode,
                role="assistant",
                text=answer.text,
                status=answer.status.value,
                resolved_question=answer.resolved_text,
                evidence=[item.model_dump() for item in evidence_items],
                notes=list(answer.notes),
                trace=[
                    dict(tool=call.tool, args=dict(call.args), ms=call.ms, ok=call.ok, note=call.note)
                    for call in answer.trace
                ],
                elapsed_ms=answer.elapsed_ms,
                max_messages=settings.conversation_max_messages,
                graph_path=answer.graph_path,
                gate=answer.gate,
                cypher=answer.cypher,
            )
        except Exception:
            logger.warning("failed to append conversation message", exc_info=True)

        return ChatResponse(
            answer=answer.text,
            status=answer.status.value,
            intent=answer.intent,
            evidence=evidence_items,
            disclaimer=answer.disclaimer,
            meta=ChatMeta(
                intent=answer.intent,
                route=answer.route.value if answer.route else None,
                mode=answer.mode,
                timings=dict(answer.timings),
                notes=list(answer.notes),
                agent_trace=[
                    TraceItem(tool=call.tool, args=dict(call.args), ms=call.ms, ok=call.ok, note=call.note)
                    for call in answer.trace
                ],
                cached=answer.cached,
                elapsed_ms=answer.elapsed_ms,
                degraded=answer.degraded,
                blocked=answer.blocked,
                graph_path=answer.graph_path,
                gate=answer.gate,
                cypher=answer.cypher,
            ),
            conversation_id=conversation["id"],
            message_id=message_id,
            resolved_question=answer.resolved_text,
        )

    # 管理端展示的配置项：只读的是运行参数，可写的是白名单里的两项。
    # 任何密钥（API key、数据库口令、JWT secret）都不出现在这里。
    DISPLAY_SETTINGS = (
        "agent_timeout_s",
        "agent_max_steps",
        "hybrid_doc_top_k",
        "agent_max_tool_calls",
        "retrieval_min_score",
        "graph_topk",
        "graph_recall_gate",
        "final_topk",
        "auto_strategy",
        "llm_model",
        "cache_ttl_s",
    )

    def _config_items() -> list[ConfigItem]:
        """组装配置快照。

        Returns:
            配置项列表，标注来源与是否可改。
        """
        overrides = store.overrides()
        items: list[ConfigItem] = []
        for key in DISPLAY_SETTINGS:
            raw = overrides.get(key)
            value = raw if raw is not None else str(getattr(settings, key, ""))
            items.append(
                ConfigItem(
                    key=key,
                    value=value,
                    source="override" if raw is not None else "env",
                    editable=key in EDITABLE_SETTINGS,
                )
            )
        return items

    @app.get("/v1/admin/health", response_model=HealthResponse, tags=["admin"])
    def admin_health(_: Session = Depends(admin_user)) -> HealthResponse:
        """管理端健康明细（与 /health 同源，但要求管理员身份）。"""
        return health()

    @app.post("/v1/admin/health/deep", response_model=HealthResponse, tags=["admin"])
    def admin_health_deep(_: Session = Depends(admin_user)) -> HealthResponse:
        """管理端深度健康检查：真的连一次依赖，结果缓存 60 秒。"""
        return _health_response(container.health.check(deep=True))

    @app.get("/v1/admin/config", response_model=ConfigResponse, tags=["admin"])
    def admin_config(_: Session = Depends(admin_user)) -> ConfigResponse:
        """返回配置快照。"""
        return ConfigResponse(items=_config_items())

    @app.patch("/v1/admin/config", response_model=ConfigResponse, tags=["admin"])
    def patch_config(payload: ConfigPatch, _: Session = Depends(admin_user)):
        """在线修改白名单内的配置项并立即生效。"""
        # 只允许改「界面上看得见」的项：否则会出现一条没有入口的写路径
        if payload.key not in DISPLAY_SETTINGS or payload.key not in EDITABLE_SETTINGS:
            return JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    error=ErrorBody(code="setting_not_editable", message="该配置项不支持在线修改。")
                ).model_dump(),
            )
        try:
            value = coerce_setting(payload.key, payload.value)
        except (TypeError, ValueError):
            return JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    error=ErrorBody(code="invalid_setting_value", message="配置值格式不正确。")
                ).model_dump(),
            )
        store.set_override(payload.key, payload.value)
        if container.apply_settings is not None:
            container.apply_settings({payload.key: value})
        return ConfigResponse(items=_config_items())

    @app.get("/v1/admin/errors", response_model=ErrorListResponse, tags=["admin"])
    def admin_errors(
        level: str | None = None,
        limit: int = 50,
        _: Session = Depends(admin_user),
    ) -> ErrorListResponse:
        """返回最近的异常事件（不含用户问题原文）。"""
        return ErrorListResponse(items=[ErrorEventItem(**row) for row in store.recent_errors(limit=limit, level=level)])

    # --- 问答记录（管理员）---
    @app.get("/v1/admin/records", response_model=QaRecordListResponse, tags=["admin"])
    def admin_records(
        limit: int = 10,
        page: int = Query(1, ge=1),
        status: str | None = None,
        handled: bool | None = None,
        mode: Literal["rag", "graph", "hybrid", "agent"] | None = None,
        _: Session = Depends(admin_user),
    ) -> QaRecordListResponse:
        """返回最近的问答记录（分页）。

        Args:
            limit: 每页条数（服务端收敛到 1~200），管理端固定 10。
            page: 页码，从 1 开始；超出范围时返回空列表但 `total` 仍给出。
            status: `poor` 表示只看依据不足与错误，其它值按状态精确过滤。
            handled: 是否已处理；None 表示全部。
            mode: 按回答模式筛选（rag / graph / hybrid / agent）；None 表示全部。

        Returns:
            按时间倒序的记录列表，附本页分布、总条数与页码。
        """
        page_size = max(1, min(int(limit), 200))
        current = max(1, int(page))
        rows = store.recent_qa(
            limit=page_size,
            offset=(current - 1) * page_size,
            status=status,
            handled=handled,
            mode=mode,
        )
        items = [QaRecordItem(**row) for row in rows]
        summary = QaRecordSummary(
            total=len(items),
            gate_blocked=sum(1 for item in items if _is_gate_blocked(item.gate)),
        )
        for item in items:
            if item.graph_path == "template":
                summary.template += 1
            elif item.graph_path == "nl2cypher":
                summary.nl2cypher += 1
            elif item.graph_path == "none":
                summary.none += 1
            if item.mode == "rag":
                summary.rag += 1
            elif item.mode == "graph":
                summary.graph += 1
            elif item.mode == "hybrid":
                summary.hybrid += 1
            elif item.mode == "agent":
                summary.agent += 1
            elif item.mode == "auto":
                # 老调用方与探针脚本会走 auto：旧路由不是界面上的模式，但记录里要能数出来
                summary.auto += 1
        return QaRecordListResponse(
            items=items,
            summary=summary,
            total=store.qa_count(status=status, handled=handled, mode=mode),
            page=current,
            page_size=page_size,
        )

    @app.patch("/v1/admin/records/{record_id}", tags=["admin"])
    def update_record(
        record_id: int,
        payload: QaRecordPatch,
        _: Session = Depends(admin_user),
    ) -> dict:
        """标记一条问答记录是否已处理。

        Returns:
            `{"ok": true}` 表示记录存在并已更新；记录不存在时为 `{"ok": false}`。
        """
        return {"ok": store.set_qa_handled(record_id, payload.handled)}

    @app.delete("/v1/admin/records", tags=["admin"])
    def delete_records(_: Session = Depends(admin_user)) -> dict:
        """清空全部问答记录。

        Returns:
            `{"deleted": 删除行数}`。
        """
        return {"deleted": store.clear_qa()}

    @app.get("/v1/admin/corpus", response_model=CorpusResponse, tags=["admin"])
    def admin_corpus(_: Session = Depends(admin_user)) -> CorpusResponse:
        """返回上次构建的语料快照（概览页用）。

        Returns:
            文件数 / 页数 / 块数 / 构建时间；manifest 不可读时 `available=False`。
        """
        snapshot = last_build(settings)
        if not snapshot:
            return CorpusResponse(available=False)
        manifest = {}
        try:
            manifest_path = settings.resolve("var/ingest_manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
        report = manifest.get("report") or {}
        return CorpusResponse(
            files=int(snapshot.get("files") or 0),
            pages=int(report.get("pages") or 0),
            chunks=int(snapshot.get("chunks") or 0),
            elapsed_s=float(snapshot.get("elapsed_s") or 0.0),
            built_at=str(snapshot.get("created_at") or "") or None,
            collection=str(snapshot.get("collection") or ""),
            available=True,
        )

    # --- 文献上传（管理员）---
    # 只落盘、不入库：语料目录与上传目录是分开的，运维把文件拷进语料目录后再跑入库脚本。
    @app.get("/v1/admin/documents", response_model=DocumentListResponse, tags=["admin"])
    def list_documents(_: Session = Depends(admin_user)) -> DocumentListResponse:
        """列出上传目录里的 PDF。"""
        directory = settings.upload_path
        return DocumentListResponse(items=_document_items(directory), directory=settings.upload_dir)

    @app.post("/v1/admin/documents", response_model=DocumentUploadResponse, tags=["admin"])
    async def upload_document(request: Request, _: Session = Depends(admin_user)) -> DocumentUploadResponse:
        """接收一个 PDF 并落盘（按内容哈希去重）。

        不用 multipart：`python-multipart` 不在依赖里，前端直接发原始字节，
        文件名放在 `X-Filename` 头里（URL 编码，兼容中文）。

        Returns:
            是否重复、实际文件名与最新列表。

        Raises:
            HTTPException: 文件名不合法或超过大小上限时返回 400。
        """
        name = _safe_upload_name(request.headers.get("x-filename", ""))
        if name is None:
            raise HTTPException(status_code=400, detail="invalid_filename")
        declared = request.headers.get("content-length")
        if declared and int(declared) > _UPLOAD_MAX_BYTES:
            raise HTTPException(status_code=400, detail="file_too_large")
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="empty_file")
        if len(payload) > _UPLOAD_MAX_BYTES:
            raise HTTPException(status_code=400, detail="file_too_large")

        directory = settings.upload_path
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(payload).hexdigest()
        for existing in _document_items(directory):
            if existing.sha256 == digest:
                return DocumentUploadResponse(
                    duplicate=True, name=existing.name, items=_document_items(directory)
                )

        target = directory / name
        # 同名不同内容：加序号，不覆盖已有文件
        stem, suffix = target.stem, target.suffix
        index = 2
        while target.exists():
            target = directory / f"{stem} ({index}){suffix}"
            index += 1
        # 先写临时文件再改名：写一半失败不会留下一个坏 PDF
        temp = target.with_suffix(target.suffix + ".part")
        temp.write_bytes(payload)
        temp.replace(target)
        logger.info("document uploaded: %s (%d bytes)", target.name, len(payload))
        return DocumentUploadResponse(duplicate=False, name=target.name, items=_document_items(directory))

    @app.delete("/v1/admin/documents/{name}", response_model=DocumentListResponse, tags=["admin"])
    def delete_document(name: str, _: Session = Depends(admin_user)) -> DocumentListResponse:
        """删除上传目录里的一个文件。

        Args:
            name: 文件名（只接受 basename，拒绝路径成分）。

        Returns:
            删除后的最新列表。

        Raises:
            HTTPException: 文件名不合法返回 400；文件不存在返回 404。
        """
        safe = _safe_upload_name(name)
        if safe is None:
            raise HTTPException(status_code=400, detail="invalid_filename")
        directory = settings.upload_path
        target = directory / safe
        if target.parent.resolve() != directory.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="document_not_found")
        target.unlink()
        logger.info("document deleted: %s", safe)
        return DocumentListResponse(items=_document_items(directory), directory=settings.upload_dir)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """把请求体校验错误转换为统一错误信封。"""
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorBody(code="invalid_request", message="请求参数不合法，请检查问题内容。")
            ).model_dump(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        """把 HTTPException 转换为统一错误信封（不暴露 detail）。"""
        # 管理员调用问答接口是明确的业务拒绝，给前端一个可区分的错误码
        if exc.detail == "admin_no_chat":
            return JSONResponse(
                status_code=exc.status_code,
                content=ErrorResponse(
                    error=ErrorBody(
                        code="admin_no_chat",
                        message="管理员账号不提供问答功能，请使用咨询人员账号。",
                    )
                ).model_dump(),
            )
        # 会话相关的业务拒绝：给前端可区分的错误码，而不是笼统的 http_error
        business = {
            "conversation_not_found": ("conversation_not_found", "会话不存在，或不属于当前账号。"),
            "conversation_full": ("conversation_full", "这个会话的消息已达上限，请新建会话。"),
            "too_many_conversations": ("too_many_conversations", "会话数量已达上限，请先删除一些会话。"),
            "conversation_mode_mismatch": (
                "conversation_mode_mismatch",
                "这个会话用的是另一种检索方式，换方式请新建会话。",
            ),
            # 文献上传：给可区分的错误码，前端按码提示，而不是笼统的 http_error
            "invalid_filename": ("invalid_filename", "文件名不合法：只接受一个 PDF 文件名，不能带路径。"),
            "file_too_large": ("file_too_large", "文件超过 20 MB 上限。"),
            "empty_file": ("empty_file", "文件内容为空。"),
            "document_not_found": ("document_not_found", "上传目录里没有这个文件。"),
        }.get(str(exc.detail))
        if business is not None:
            code, message = business
            return JSONResponse(
                status_code=exc.status_code,
                content=ErrorResponse(error=ErrorBody(code=code, message=message)).model_dump(),
            )
        code = {
            401: "unauthenticated",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
        }.get(exc.status_code, "http_error")
        message = {
            401: "请先登录后再使用该功能。",
            403: "当前账号无权访问该功能。",
            404: "请求的资源不存在。",
        }.get(exc.status_code, "请求无法处理。")
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error=ErrorBody(code=code, message=message)).model_dump(),
        )

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, exc: Exception):
        """兜底未捕获异常：记录堆栈与事件，仅向用户返回通用提示。"""
        started = getattr(request.state, "started_at", None)
        cost = int((time.perf_counter() - started) * 1000) if started else 0
        request_id = getattr(request.state, "request_id", None)
        logger.exception("unhandled error on %s %s (%dms)", request.method, request.url.path, cost)
        store.record_error(
            level="error",
            code="internal_error",
            message=type(exc).__name__,
            path=request.url.path,
            elapsed_ms=cost,
            request_id=request_id,
            detail=f"{type(exc).__name__}: {str(exc)[:200]}",
        )
        # 兜底处理器在中间件栈之外执行，中间件补不了响应头，只能在这里带上
        headers = {"X-Request-Id": request_id} if request_id else None
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error=ErrorBody(code="internal_error", message="服务暂时不可用，请稍后重试。")
            ).model_dump(),
            headers=headers,
        )

    @app.middleware("http")
    async def attach_start_time(request: Request, call_next):
        """记录请求开始时间与请求 id，并把 id 回传给客户端。"""
        request.state.started_at = time.perf_counter()
        request.state.request_id = uuid.uuid4().hex[:8]
        response = await call_next(request)
        # 便于用户报障时把前端看到的 id 与异常日志对上
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    return app
