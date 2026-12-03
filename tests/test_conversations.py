"""会话与多轮上下文的接口测试。"""

from __future__ import annotations

from contexts.medical_qa.infrastructure.app_store import AppStore
from tests.fakes import FakeQA, make_settings
from tests.test_api import make_client


def test_create_list_rename_delete():
    client = make_client(as_role="user")
    created = client.post("/v1/conversations", json={"title": "测试会话"}).json()
    assert created["title"] == "测试会话"
    assert created["message_count"] == 0

    listing = client.get("/v1/conversations").json()["items"]
    assert [row["id"] for row in listing] == [created["id"]]

    renamed = client.patch(f"/v1/conversations/{created['id']}", json={"title": "改名"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "改名"

    assert client.delete(f"/v1/conversations/{created['id']}").status_code == 204
    assert client.get("/v1/conversations").json()["items"] == []


def test_chat_creates_conversation_and_keeps_thread():
    qa = FakeQA()
    client = make_client(qa=qa, as_role="user")

    first = client.post("/v1/chat", json={"question": "高血压有什么症状", "mode": "graph"}).json()
    conversation_id = first["conversation_id"]
    assert conversation_id and first["message_id"]
    assert qa.histories[0] == []  # 首轮没有上文

    second = client.post(
        "/v1/chat",
        json={"question": "它怎么治", "mode": "graph", "conversation_id": conversation_id},
    ).json()
    assert second["conversation_id"] == conversation_id
    # 第二轮把上一问一答带给了用例层
    assert qa.histories[1] == [("user", "高血压有什么症状"), ("assistant", "默认回答")]

    detail = client.get(f"/v1/conversations/{conversation_id}").json()
    assert detail["message_count"] == 4
    assert [row["role"] for row in detail["messages"]] == ["user", "assistant", "user", "assistant"]


def test_mode_is_locked_by_first_question():
    qa = FakeQA()
    client = make_client(qa=qa, as_role="user")
    first = client.post("/v1/chat", json={"question": "高血压有什么症状", "mode": "graph"}).json()

    # 同一会话换模式提问：明确拒绝，而不是偷偷写到另一条线程
    blocked = client.post(
        "/v1/chat",
        json={"question": "它怎么治", "mode": "rag", "conversation_id": first["conversation_id"]},
    )
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "conversation_mode_mismatch"

    # 换模式提问等于开新会话：老会话留着，新会话不带上文
    second = client.post("/v1/chat", json={"question": "它怎么治", "mode": "rag"}).json()
    assert second["conversation_id"] != first["conversation_id"]
    assert qa.histories[1] == []
    listing = client.get("/v1/conversations").json()["items"]
    assert {row["mode"] for row in listing} == {"graph", "rag"}


def test_empty_conversation_locks_mode_when_asked():
    client = make_client(qa=FakeQA(), as_role="user")
    created = client.post("/v1/conversations", json={"title": "空会话"}).json()
    assert created["mode"] is None

    client.post(
        "/v1/chat",
        json={"question": "高血压", "mode": "hybrid", "conversation_id": created["id"]},
    )
    renamed = client.get(f"/v1/conversations/{created['id']}").json()
    assert renamed["mode"] == "hybrid"

    blocked = client.post(
        "/v1/chat",
        json={"question": "换一个问法", "mode": "agent", "conversation_id": created["id"]},
    )
    assert blocked.status_code == 409


def test_clear_all_conversations_keeps_qa_records():
    settings = make_settings()
    user = make_client(qa=FakeQA(), settings=settings, as_role="user")
    for question in ("高血压有什么症状", "糖尿病怎么吃"):
        user.post("/v1/chat", json={"question": question, "mode": "graph"})
    assert len(user.get("/v1/conversations").json()["items"]) == 2

    cleared = user.delete("/v1/conversations")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] == 2
    assert user.get("/v1/conversations").json()["items"] == []

    # 会话是会话、问答记录是审计：清空只动前者
    admin = make_client(settings=settings, as_role="admin")
    assert admin.get("/v1/admin/records").json()["total"] == 2


def test_unknown_conversation_is_404():
    client = make_client(qa=FakeQA(), as_role="user")
    response = client.post("/v1/chat", json={"question": "x", "conversation_id": "deadbeef"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "conversation_not_found"


def test_conversation_full_rejects_new_turn():
    settings = make_settings(conversation_max_messages=2)
    client = make_client(qa=FakeQA(), settings=settings, as_role="user")
    first = client.post("/v1/chat", json={"question": "高血压有什么症状", "mode": "graph"}).json()
    response = client.post(
        "/v1/chat",
        json={"question": "再来", "mode": "graph", "conversation_id": first["conversation_id"]},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conversation_full"


def test_legacy_conversation_mode_is_derived_from_first_message(tmp_path):
    """老库没有 conversation.mode：读取时按首条消息现算，且取「首条」不取「最后一条」。"""
    store = AppStore(tmp_path / "app.db")
    conversation = store.create_conversation(username="alice", title="老会话", max_per_user=5)
    assert conversation is not None and conversation["mode"] is None
    # 模拟锁定前写入的混杂线程：graph 先问、rag 后问
    for mode in ("graph", "rag"):
        for role in ("user", "assistant"):
            store.append_message(
                conversation_id=conversation["id"],
                mode=mode,
                role=role,
                text="q",
                max_messages=10,
            )
    assert store.get_conversation(conversation["id"], "alice")["mode"] == "graph"
    assert store.list_conversations("alice")[0]["mode"] == "graph"


def test_clear_conversations_only_clears_own(tmp_path):
    store = AppStore(tmp_path / "app.db")
    mine = store.create_conversation(username="alice", title="a", max_per_user=5)
    store.create_conversation(username="alice", title="b", max_per_user=5)
    store.create_conversation(username="bob", title="c", max_per_user=5)
    store.append_message(
        conversation_id=mine["id"], mode="graph", role="user", text="q", max_messages=10
    )

    assert store.clear_conversations("alice") == 2
    assert store.list_conversations("alice") == []
    assert store.list_messages(mine["id"]) == []
    assert len(store.list_conversations("bob")) == 1
    # 已经是空的了，再清一次是 0 而不是报错
    assert store.clear_conversations("alice") == 0


def test_conversation_is_private(tmp_path):
    store = AppStore(tmp_path / "app.db")
    conversation = store.create_conversation(username="alice", title="x", max_per_user=5)
    assert conversation is not None
    assert store.get_conversation(conversation["id"], "bob") is None
    assert store.get_conversation(conversation["id"], "alice") is not None
    assert store.delete_conversation(conversation["id"], "bob") is False


def test_conversation_limit_recycles_empty_ones(tmp_path):
    store = AppStore(tmp_path / "app.db")
    first = store.create_conversation(username="alice", title="a", max_per_user=2)
    second = store.create_conversation(username="alice", title="b", max_per_user=2)
    # 两个空会话：再建一个会回收最旧的那个
    third = store.create_conversation(username="alice", title="c", max_per_user=2)
    assert first and second and third
    assert len(store.list_conversations("alice")) == 2

    # 两个会话都有消息后，再建就应被拒绝
    for conversation in (second, third):
        store.append_message(
            conversation_id=conversation["id"],
            mode="graph",
            role="user",
            text="q",
            max_messages=10,
        )
    assert store.create_conversation(username="alice", title="d", max_per_user=2) is None
