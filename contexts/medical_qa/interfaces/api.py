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

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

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
    ServiceInfo,
    SessionResponse,
    TraceItem,
)

logger = logging.getLogger(__name__)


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
        answer = qa.answer(payload.question, payload.mode)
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
            )
        except Exception:
            logger.warning("failed to record qa", exc_info=True)
        # 只记录「机器故障导致的失败」，不记录依据不足（那是正常的业务结论）
        if answer.status is AnswerStatus.ERROR:
            store.record_error(
                level="error",
                code=answer.intent or "answer_error",
                message=answer.text[:120],
                path="/v1/chat",
                elapsed_ms=answer.elapsed_ms,
                request_id=request_id,
                mode=answer.mode,
                detail="/".join(answer.notes)[:300] if answer.notes else None,
            )
        return ChatResponse(
            answer=answer.text,
            status=answer.status.value,
            intent=answer.intent,
            evidence=[
                EvidenceItem(
                    kind=item.kind.value,
                    title=item.title,
                    detail=item.detail,
                    source=item.source,
                    # stage 由证据类型派生：图谱证据来自 graph 路，文献证据来自 rag 路
                    stage="graph" if item.kind is EvidenceKind.GRAPH else "rag",
                )
                for item in answer.evidence
            ],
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
            ),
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
        limit: int = 50,
        status: str | None = None,
        handled: bool | None = None,
        _: Session = Depends(admin_user),
    ) -> QaRecordListResponse:
        """返回最近的问答记录。

        Args:
            limit: 最多返回条数（服务端收敛到 1~200）。
            status: `poor` 表示只看依据不足与错误，其它值按状态精确过滤。
            handled: 是否已处理；None 表示全部。

        Returns:
            按时间倒序的记录列表。
        """
        return QaRecordListResponse(
            items=[
                QaRecordItem(**row)
                for row in store.recent_qa(limit=limit, status=status, handled=handled)
            ]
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

    @app.post("/v1/admin/reindex", status_code=202, tags=["admin"])
    def reindex(_: Session = Depends(admin_user)) -> dict:
        """触发一次向量库重建（异步）。

        Returns:
            启动状态字典；已在运行时返回 already_running。

        Raises:
            HTTPException: 重建服务未装配时返回 503。
        """
        if container.reindex is None:
            raise HTTPException(status_code=503, detail="reindex unavailable")
        return container.reindex.start()

    @app.get("/v1/admin/reindex", tags=["admin"])
    def reindex_status(_: Session = Depends(admin_user)) -> dict:
        """查询重建状态。

        Returns:
            状态快照字典。

        Raises:
            HTTPException: 重建服务未装配时返回 503。
        """
        if container.reindex is None:
            raise HTTPException(status_code=503, detail="reindex unavailable")
        return container.reindex.status()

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
