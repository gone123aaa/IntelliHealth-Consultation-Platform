"""资格门槛灰度回放：把 28 道探针题在 graph 模式下打三轮，落一份可人工复核的 CSV。

用途（docs/08 §13.6）：
- 切 `graph_recall_gate=2` 之前，用固定探针集攒「如果开启会拦谁、放行了谁」的样本；
- 每道题单轮（新建会话 → 提问 → 删会话），避免问句改写改写掉原始问法。

要求：服务在跑，且 `graph_recall_gate=1`（影子）。开关不是 1 时脚本直接退出——
在 `2` 下被拦的题不会产生答案，样本就断了。

用法：
    python scripts/gate_replay.py                    # 3 轮
    python scripts/gate_replay.py --rounds 1         # 冒烟
    python scripts/gate_replay.py --out var/today.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "http://127.0.0.1:8000"


def _call(path: str, payload: dict | None, cookie: str | None, method: str = "GET"):
    """发一次请求。

    Args:
        path: 相对路径。
        payload: JSON 请求体；None 表示不带体。
        cookie: 会话 Cookie。
        method: HTTP 方法。

    Returns:
        (状态码, 响应字典, set-cookie 头)。
    """
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method=method,
    )
    if cookie:
        request.add_header("Cookie", cookie)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = response.read().decode("utf-8")
            return response.status, (json.loads(body) if body else {}), response.headers.get("set-cookie") or ""
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8")[:200]}, ""


def login(username: str, password: str) -> str:
    """登录并返回 Cookie。

    Args:
        username: 账号。
        password: 口令。

    Returns:
        `xl_session=...` 形式的 Cookie 片段。
    """
    _, _, set_cookie = _call("/v1/auth/login", {"username": username, "password": password}, None, "POST")
    return set_cookie.split(";")[0]


def gate_mode(admin_cookie: str) -> str:
    """读取当前资格门槛模式。

    Args:
        admin_cookie: 管理员 Cookie。

    Returns:
        配置值字符串；读不到返回空串。
    """
    _, body, _ = _call("/v1/admin/config", None, admin_cookie)
    for item in body.get("items", []):
        if item.get("key") == "graph_recall_gate":
            return str(item.get("value"))
    return ""


def ask_one(cookie: str, question: str) -> tuple[dict, str]:
    """单轮提问（新建会话 → 提问 → 删会话）。

    Args:
        cookie: 用户 Cookie。
        question: 问题原文。

    Returns:
        (响应体, 错误说明)；成功时错误说明为空串。
    """
    status, created, _ = _call("/v1/conversations", {}, cookie, "POST")
    if status != 201:
        return {}, f"create_conversation HTTP {status}"
    conversation_id = created["id"]
    try:
        status, payload, _ = _call(
            "/v1/chat",
            {"question": question, "mode": "graph", "conversation_id": conversation_id},
            cookie,
            "POST",
        )
        if status != 200:
            return {}, f"chat HTTP {status}"
        return payload, ""
    finally:
        _call(f"/v1/conversations/{conversation_id}", None, cookie, "DELETE")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        参数对象。
    """
    parser = argparse.ArgumentParser(description="资格门槛灰度回放")
    parser.add_argument("--set", default="data/eval/gate_probe.json", help="探针集路径")
    parser.add_argument("--rounds", type=int, default=3, help="回放轮数")
    parser.add_argument("--out", default="", help="CSV 输出路径；缺省按时间戳生成")
    return parser.parse_args()


def main() -> int:
    """执行回放并写 CSV。

    Returns:
        进程退出码：0 成功，1 前置条件不满足。
    """
    args = parse_args()
    items = json.loads(Path(args.set).read_text(encoding="utf-8"))["items"]
    user_cookie = login("consultant", "Consult@2026")
    admin_cookie = login("admin", "Admin@2026")
    mode = gate_mode(admin_cookie)
    if mode != "1":
        print(f"当前 graph_recall_gate={mode!r}，回放必须为 1（影子）。请先改回 1 再跑。")
        return 1

    out = Path(args.out or f"var/gate_replay_{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    started_at = time.perf_counter()

    for round_no in range(1, max(1, args.rounds) + 1):
        for item in items:
            payload, error = ask_one(user_cookie, item["question"])
            meta = payload.get("meta", {}) if payload else {}
            rows.append(
                {
                    "round": round_no,
                    "id": item["id"],
                    "type": item["type"],
                    "question": item["question"],
                    "error": error,
                    "intent": meta.get("intent", ""),
                    "gate": meta.get("gate", ""),
                    "path": meta.get("graph_path", ""),
                    "status": payload.get("status", ""),
                    "elapsed_ms": meta.get("elapsed_ms", ""),
                    "verify_ms": (meta.get("timings") or {}).get("verify", ""),
                    "answer": (payload.get("answer", "") or "").replace("\n", " ")[:300],
                    "verdict": "",
                    "reason": "",
                }
            )
            flag = "!" if error else " "
            gate = str(meta.get("gate") or "-")
            print(
                f"[{round_no}] {flag} {item['id']} {gate:<32} "
                f"{str(payload.get('status', '-')):<12} {item['question']}"
            )

    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    blocked = [row for row in rows if str(row["gate"]).startswith("shadow:")]
    # 影子模式下所有题都会执行：真正的「放行」是判定通过且没被标影子
    passed = [row for row in rows if row["path"] == "nl2cypher" and not str(row["gate"]).startswith("shadow:")]
    blocked_ok = [row for row in blocked if row["status"] == "ok"]
    print()
    print(f"共 {len(rows)} 条，用时 {int(time.perf_counter() - started_at)} s")
    print(f"会被拦下（shadow）：{len(blocked)} 条，其中 {len(blocked_ok)} 条当前 status=ok（大概率是错答）")
    print(f"放行并走 NL2Cypher：{len(passed)} 条")
    print(f"CSV：{out}")
    print()
    print("待复核（放行的题）：")
    for row in passed:
        print(f"  - {row['question']} → {row['answer'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
