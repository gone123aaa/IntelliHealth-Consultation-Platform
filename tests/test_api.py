from __future__ import annotations

import re

from fastapi.testclient import TestClient

from contexts.medical_qa.domain.model import Answer, AnswerStatus, Evidence, EvidenceKind, Route
from contexts.medical_qa.infrastructure.health import HealthReport
from contexts.medical_qa.interfaces.api import create_app
from contexts.medical_qa.interfaces.container import Container
from tests.fakes import FakeHealthChecker, FakeQA, make_settings

USER = ("consultant", "pw-user")
ADMIN = ("admin", "pw-admin")


def make_client(
    checker=None,
    qa=None,
    reindex=None,
    settings=None,
    raise_server_exceptions: bool = True,
    as_role: str | None = "user",
) -> TestClient:
    """构造测试客户端，默认以咨询人员身份登录。

    Args:
        checker: 健康检查器替身。
        qa: 问答用例替身。
        reindex: 重建服务替身。
        settings: 运行配置。
        raise_server_exceptions: 是否让服务端异常直接抛出。
        as_role: `user` / `admin` / None（不登录）。

    Returns:
        已就绪的 TestClient。
    """
    client = TestClient(
        create_app(
            Container(
                settings=settings or make_settings(),
                health=checker or FakeHealthChecker(),
                qa=qa,
                reindex=reindex,
            )
        ),
        raise_server_exceptions=raise_server_exceptions,
    )
    if as_role is not None:
        username, password = ADMIN if as_role == "admin" else USER
        response = client.post("/v1/auth/login", json={"username": username, "password": password})
        assert response.status_code == 200, response.text
    return client


class FakeReindex:
    def __init__(self) -> None:
        self.started = 0

    def start(self) -> dict:
        self.started += 1
        return {"status": "started", "running": True}

    def status(self) -> dict:
        return {"running": False, "ok": True}


def test_service_info():
    client = make_client(FakeHealthChecker())
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "大健康 AI 智能问述平台"
    assert body["version"]


def test_health_ok():
    report = HealthReport(
        status="ok",
        ready=True,
        components={"neo4j": {"ok": True, "detail": "connected", "elapsed_ms": 3}},
        version="1.0.0",
    )
    r = make_client(FakeHealthChecker(report)).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["components"]["neo4j"]["ok"] is True


def test_health_degraded():
    report = HealthReport(
        status="degraded",
        ready=False,
        components={"neo4j": {"ok": False, "detail": "down", "elapsed_ms": 2}},
    )
    body = make_client(FakeHealthChecker(report)).get("/health").json()
    assert body["status"] == "degraded"
    assert body["ready"] is False


def test_health_never_leaks_internal_error():
    checker = FakeHealthChecker(raises=RuntimeError("neo4j://user:pw@host exploded"))
    r = make_client(checker, raise_server_exceptions=False).get("/health")
    assert r.status_code == 500
    text = r.text
    assert "exploded" not in text
    assert "Traceback" not in text
    assert r.json()["error"]["code"] == "internal_error"


def test_unknown_route_returns_structured_error():
    r = make_client(FakeHealthChecker()).get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


# --- 登录与会话 ---


def test_login_sets_http_only_cookie():
    client = make_client(as_role=None)
    r = client.post("/v1/auth/login", json={"username": USER[0], "password": USER[1]})
    assert r.status_code == 200
    assert r.json()["role"] == "user"
    assert r.json()["role_label"] == "咨询人员"
    cookie = r.headers["set-cookie"]
    assert "httponly" in cookie.lower()
    assert "samesite=lax" in cookie.lower()


def test_login_rejects_wrong_password():
    client = make_client(as_role=None)
    r = client.post("/v1/auth/login", json={"username": USER[0], "password": "nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "bad_credentials"


def test_login_rejects_unknown_user_with_same_status():
    client = make_client(as_role=None)
    r = client.post("/v1/auth/login", json={"username": "ghost", "password": "nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "bad_credentials"


def test_me_requires_login():
    client = make_client(as_role=None)
    r = client.get("/v1/auth/me")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthenticated"


def test_me_returns_session():
    body = make_client().get("/v1/auth/me").json()
    assert body["username"] == USER[0]
    assert body["role"] == "user"


def test_logout_clears_session():
    client = make_client()
    client.post("/v1/auth/logout")
    assert client.get("/v1/auth/me").status_code == 401


def test_tampered_cookie_is_rejected():
    client = make_client(as_role=None)
    client.cookies.set("xl_session", "abc.def.ghi")
    assert client.get("/v1/auth/me").status_code == 401


# --- 问答接口需要登录 ---


def test_chat_requires_login():
    r = make_client(as_role=None).post("/v1/chat", json={"question": "高血压有什么症状"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthenticated"


def test_chat_returns_contract():
    answer = Answer(
        text="高血压的常见症状包括：头痛、头晕。",
        status=AnswerStatus.OK,
        intent="DISEASE_SYMPTOM",
        route=Route.GRAPH,
        evidence=(Evidence(kind=EvidenceKind.GRAPH, title="高血压", detail="疾病-症状（知识图谱）"),),
        disclaimer="仅供参考",
        elapsed_ms=12,
    )
    qa = FakeQA(answer)
    r = make_client(qa=qa).post("/v1/chat", json={"question": "高血压有什么症状"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("高血压")
    assert body["status"] == "ok"
    assert body["intent"] == "DISEASE_SYMPTOM"
    assert body["evidence"][0]["kind"] == "graph"
    assert body["disclaimer"] == "仅供参考"
    assert body["meta"]["route"] == "graph"
    assert body["meta"]["elapsed_ms"] == 12
    assert qa.questions == ["高血压有什么症状"]


def test_chat_rejects_empty_question():
    r = make_client(qa=FakeQA()).post("/v1/chat", json={"question": ""})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


def test_chat_accepts_agent_mode():
    """工具调用模式已恢复：HTTP 面接受，回显的 mode 就是 agent。"""
    qa = FakeQA()
    r = make_client(qa=qa).post("/v1/chat", json={"question": "高血压", "mode": "agent"})
    assert r.status_code == 200
    assert r.json()["meta"]["mode"] == "agent"
    assert qa.modes == ["agent"]


def test_admin_cannot_chat():
    r = make_client(qa=FakeQA(), as_role="admin").post("/v1/chat", json={"question": "高血压"})
    assert r.status_code == 403
    body = r.json()
    assert body["error"]["code"] == "admin_no_chat"
    assert body["error"]["message"] == "管理员账号不提供问答功能，请使用咨询人员账号。"


def test_request_id_header_is_returned():
    r = make_client(qa=FakeQA()).post("/v1/chat", json={"question": "高血压"})
    assert re.fullmatch(r"[0-9a-f]{8}", r.headers["x-request-id"])
    # 错误响应也带，用户报障时能直接对上日志
    admin = make_client(qa=FakeQA(), as_role="admin").post("/v1/chat", json={"question": "高血压"})
    assert re.fullmatch(r"[0-9a-f]{8}", admin.headers["x-request-id"])


def test_chat_without_qa_returns_503():
    r = make_client().post("/v1/chat", json={"question": "你好"})
    assert r.status_code == 503


def test_chat_error_is_masked():
    qa = FakeQA(raises=RuntimeError("sql injection in answer handler"))
    r = make_client(qa=qa, raise_server_exceptions=False).post(
        "/v1/chat", json={"question": "高血压"}
    )
    assert r.status_code == 500
    assert "sql injection" not in r.text
    assert "Traceback" not in r.text


# --- 管理接口按角色鉴权 ---


def test_admin_requires_login():
    r = make_client(as_role=None).get("/v1/admin/records")
    assert r.status_code == 401


def test_admin_rejects_normal_user():
    r = make_client(as_role="user").get("/v1/admin/records")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"


def test_admin_reindex_endpoint_is_removed():
    """2026-12-05：重建入口从管理端下线（服务保留，改由运维脚本触发）。"""
    admin = make_client(as_role="admin")
    assert admin.post("/v1/admin/reindex").status_code == 404
    assert admin.get("/v1/admin/reindex").status_code == 404


def test_admin_health_and_config():
    body = make_client(as_role="admin").get("/v1/admin/config").json()
    keys = {item["key"] for item in body["items"]}
    assert "hybrid_doc_top_k" in keys
    # 工具模式恢复后，它的三个旋钮回到配置表；max_tool_calls 仍只读
    assert {"agent_timeout_s", "agent_max_steps", "agent_max_tool_calls"} <= keys
    editable = {item["key"] for item in body["items"] if item["editable"]}
    assert editable == {"agent_timeout_s", "agent_max_steps", "hybrid_doc_top_k", "retrieval_min_score"}
    # 2026-12-05：资格门槛从管理端下线——它不是"拦不拦"的开关，留着只会误读
    assert "graph_recall_gate" not in keys
    assert make_client(as_role="admin").get("/v1/admin/health").status_code == 200


def test_config_patch_is_whitelisted():
    client = make_client(as_role="admin")
    ok = client.patch("/v1/admin/config", json={"key": "hybrid_doc_top_k", "value": "9"})
    assert ok.status_code == 200
    assert any(item["key"] == "hybrid_doc_top_k" and item["value"] == "9" for item in ok.json()["items"])
    blocked = client.patch("/v1/admin/config", json={"key": "deepseek_api_key", "value": "x"})
    assert blocked.status_code == 400
    assert blocked.json()["error"]["code"] == "setting_not_editable"
    # 只在展示列表、但不在白名单里的项也不能改
    readonly = client.patch("/v1/admin/config", json={"key": "agent_max_tool_calls", "value": "3"})
    assert readonly.status_code == 400
    assert readonly.json()["error"]["code"] == "setting_not_editable"
    # 工具模式恢复后，超时与步数重新可改
    timeout = client.patch("/v1/admin/config", json={"key": "agent_timeout_s", "value": "7.5"})
    assert timeout.status_code == 200
    assert any(item["key"] == "agent_timeout_s" and item["value"] == "7.5" for item in timeout.json()["items"])


def test_config_patch_rejects_bad_value():
    client = make_client(as_role="admin")
    r = client.patch("/v1/admin/config", json={"key": "hybrid_doc_top_k", "value": "abc"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_setting_value"


def test_admin_errors_endpoint_lists_events():
    settings = make_settings()
    user = make_client(
        qa=FakeQA(raises=RuntimeError("boom")),
        settings=settings,
        as_role="user",
        raise_server_exceptions=False,
    )
    assert make_client(settings=settings, as_role="admin").get("/v1/admin/errors").json()["items"] == []
    response = user.post("/v1/chat", json={"question": "高血压"})
    assert response.status_code == 500
    items = make_client(settings=settings, as_role="admin").get("/v1/admin/errors").json()["items"]
    assert items[0]["code"] == "internal_error"
    assert items[0]["path"] == "/v1/chat"
    assert items[0]["request_id"] == response.headers["x-request-id"]
    assert "RuntimeError" in items[0]["detail"]


def test_chat_error_row_carries_request_context():
    settings = make_settings()
    answer = Answer(
        text="资料检索暂时不可用",
        status=AnswerStatus.ERROR,
        intent="DISEASE_DESC",
        route=Route.RAG,
        mode="rag",
        notes=("向量检索不可用", "BM25 不可用"),
        elapsed_ms=7,
    )
    user = make_client(qa=FakeQA(answer), settings=settings, as_role="user")
    response = user.post("/v1/chat", json={"question": "高血压", "mode": "rag"})
    assert response.status_code == 200
    row = make_client(settings=settings, as_role="admin").get("/v1/admin/errors").json()["items"][0]
    assert row["code"] == "DISEASE_DESC"
    assert row["request_id"] == response.headers["x-request-id"]
    assert row["mode"] == "rag"
    assert row["detail"] == "向量检索不可用/BM25 不可用"


def test_qa_records_list_and_filter_poor():
    settings = make_settings()
    ok_client = make_client(
        qa=FakeQA(Answer(text="正常回答", status=AnswerStatus.OK, intent="DISEASE_SYMPTOM")),
        settings=settings,
        as_role="user",
    )
    ok_client.post("/v1/chat", json={"question": "高血压有什么症状"})
    poor_client = make_client(
        qa=FakeQA(
            Answer(
                text="没有找到相关资料",
                status=AnswerStatus.INSUFFICIENT,
                intent="DISEASE_DESC",
                route=Route.RAG,
                mode="rag",
            )
        ),
        settings=settings,
        as_role="user",
    )
    poor_client.post("/v1/chat", json={"question": "罕见病怎么治", "mode": "rag"})

    admin = make_client(settings=settings, as_role="admin")
    items = admin.get("/v1/admin/records").json()["items"]
    assert [item["question"] for item in items] == ["罕见病怎么治", "高血压有什么症状"]
    assert items[0]["status"] == "insufficient"
    assert items[0]["answer"] == "没有找到相关资料"
    assert items[0]["intent"] == "DISEASE_DESC"
    assert items[0]["mode"] == "rag"
    assert items[0]["route"] == "rag"
    assert items[0]["username"] == "consultant"
    assert items[0]["role"] == "user"
    assert items[0]["evidence_count"] == 0
    assert items[0]["handled"] is False

    poor = admin.get("/v1/admin/records", params={"status": "poor"}).json()["items"]
    assert [item["question"] for item in poor] == ["罕见病怎么治"]
    assert admin.get("/v1/admin/records", params={"status": "ok"}).json()["items"][0]["question"] == "高血压有什么症状"


def test_qa_records_filter_by_mode_and_summary():
    settings = make_settings()
    graph_client = make_client(
        qa=FakeQA(
            Answer(
                text="根据知识图谱：头痛。",
                status=AnswerStatus.OK,
                route=Route.GRAPH,
                mode="graph",
                graph_path="nl2cypher",
                cypher="MATCH (d:Disease)-[:has_symptom]->(x) RETURN x.name AS name LIMIT 20",
            )
        ),
        settings=settings,
        as_role="user",
    )
    graph_client.post("/v1/chat", json={"question": "高血压有什么症状", "mode": "graph"})
    rag_client = make_client(
        qa=FakeQA(Answer(text="文献回答", status=AnswerStatus.OK, route=Route.RAG, mode="rag")),
        settings=settings,
        as_role="user",
    )
    rag_client.post("/v1/chat", json={"question": "限盐怎么做", "mode": "rag"})

    admin = make_client(settings=settings, as_role="admin")
    body = admin.get("/v1/admin/records").json()
    assert body["summary"] == {
        "total": 2,
        "template": 0,
        "nl2cypher": 1,
        "none": 0,
        "gate_blocked": 0,
        "rag": 1,
        "graph": 1,
        "hybrid": 0,
        "agent": 0,
        "auto": 0,
    }

    only_graph = admin.get("/v1/admin/records", params={"mode": "graph"}).json()
    assert [item["question"] for item in only_graph["items"]] == ["高血压有什么症状"]
    assert only_graph["items"][0]["mode"] == "graph"

    # 非枚举值直接被接口挡下，避免拼错参数静默返回全量
    assert admin.get("/v1/admin/records", params={"mode": "drop"}).status_code == 422


def test_generated_cypher_is_echoed_and_stored_with_the_message():
    settings = make_settings()
    cypher = "MATCH (d:Disease {name: $name})-[:recommand_drug]->(x) RETURN x.name AS name LIMIT 20"
    client = make_client(
        qa=FakeQA(
            Answer(
                text="根据知识图谱：硝苯地平。",
                status=AnswerStatus.OK,
                route=Route.GRAPH,
                mode="graph",
                graph_path="nl2cypher",
                cypher=cypher,
            )
        ),
        settings=settings,
        as_role="user",
    )
    response = client.post("/v1/chat", json={"question": "高血压吃什么药", "mode": "graph"})
    body = response.json()
    assert body["meta"]["cypher"] == cypher
    assert body["meta"]["graph_path"] == "nl2cypher"

    detail = client.get(f"/v1/conversations/{body['conversation_id']}").json()
    assistant = [item for item in detail["messages"] if item["role"] == "assistant"][0]
    # 回显要能在刷新后还在：说明它随消息一起落库了
    assert assistant["cypher"] == cypher
    assert assistant["graph_path"] == "nl2cypher"


def test_qa_records_paginate():
    settings = make_settings()
    client = make_client(qa=FakeQA(), settings=settings, as_role="user")
    for index in range(5):
        client.post("/v1/chat", json={"question": f"问题{index}"})

    admin = make_client(settings=settings, as_role="admin")
    first = admin.get("/v1/admin/records", params={"limit": 2, "page": 1}).json()
    second = admin.get("/v1/admin/records", params={"limit": 2, "page": 2}).json()
    last = admin.get("/v1/admin/records", params={"limit": 2, "page": 3}).json()

    assert first["total"] == 5 and first["page"] == 1 and first["page_size"] == 2
    assert [item["question"] for item in first["items"]] == ["问题4", "问题3"]
    assert [item["question"] for item in second["items"]] == ["问题2", "问题1"]
    assert [item["question"] for item in last["items"]] == ["问题0"]
    # 越界页：空列表但总数仍给出，前端据此收住「下一页」
    over = admin.get("/v1/admin/records", params={"limit": 2, "page": 9}).json()
    assert over["items"] == [] and over["total"] == 5
    # 页码非法值被接口挡下
    assert admin.get("/v1/admin/records", params={"page": 0}).status_code == 422
    # 默认每页 10 条（管理端 2026-12-05 从 20 收窄）
    assert admin.get("/v1/admin/records").json()["page_size"] == 10


def test_qa_record_handled_toggle_and_delete():
    settings = make_settings()
    make_client(qa=FakeQA(), settings=settings, as_role="user").post(
        "/v1/chat", json={"question": "高血压"}
    )
    admin = make_client(settings=settings, as_role="admin")
    record = admin.get("/v1/admin/records").json()["items"][0]
    assert record["handled"] is False

    patched = admin.patch(f"/v1/admin/records/{record['id']}", json={"handled": True})
    assert patched.status_code == 200
    assert patched.json() == {"ok": True}
    assert admin.get("/v1/admin/records").json()["items"][0]["handled"] is True

    missing = admin.patch("/v1/admin/records/999999", json={"handled": True})
    assert missing.status_code == 200
    assert missing.json() == {"ok": False}

    deleted = admin.delete("/v1/admin/records")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": 1}
    assert admin.get("/v1/admin/records").json()["items"] == []


def test_qa_records_are_admin_only():
    assert make_client(as_role="user").get("/v1/admin/records").status_code == 403
    assert make_client(as_role=None).get("/v1/admin/records").status_code == 401


def test_deep_health_returns_components_and_is_admin_only():
    shallow = HealthReport(
        status="ok",
        ready=True,
        components={"neo4j": {"ok": True, "detail": "connected", "elapsed_ms": 3}},
        version="1.0.0",
    )
    deep = HealthReport(
        status="degraded",
        ready=False,
        components={
            "milvus": {"ok": False, "detail": "ConnectionError", "elapsed_ms": 120},
            "neo4j": {"ok": True, "detail": "connected", "elapsed_ms": 4},
        },
        version="1.0.0",
    )
    checker = FakeHealthChecker(shallow, deep_report=deep)
    settings = make_settings()

    admin = make_client(checker, settings=settings, as_role="admin")
    response = admin.post("/v1/admin/health/deep")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["components"]["milvus"]["detail"] == "ConnectionError"
    assert checker.deep_calls == 1

    # GET 仍是浅检，不触发深检探针
    assert admin.get("/v1/admin/health").status_code == 200
    assert checker.deep_calls == 1
    assert checker.calls == 1

    assert make_client(checker, settings=settings, as_role="user").post("/v1/admin/health/deep").status_code == 403
    assert make_client(as_role=None).post("/v1/admin/health/deep").status_code == 401


def test_chat_never_returns_secrets():
    settings = make_settings(deepseek_api_key="sk-should-not-leak", neo4j_password="pw-should-not-leak")
    answer = Answer(text="正常回答", status=AnswerStatus.OK)
    r = make_client(qa=FakeQA(answer), settings=settings).post("/v1/chat", json={"question": "你好"})
    assert "sk-should-not-leak" not in r.text
    assert "pw-should-not-leak" not in r.text
