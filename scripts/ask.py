"""单句提问：直接打 `/v1/chat`，把结论和证据打出来。

用途：人工抽检某一句在某个模式下的实际表现，不用起脚本跑整套题单。

**为什么内置登录**：服务端 `/v1/chat` 要求登录态，不登录会直接 401。
早期版本就是漏了这一步，只能改用 PowerShell 拼请求——那条路上中文问句会被
打成 `?????`，看起来像「检索全空」，实际是客户端把问题弄坏了。
这里用 Python 发 UTF-8 请求并带上 cookie，问句原样送到服务端。

用法：
    python scripts/ask.py "高血压吃什么药有副作用吗"
    python scripts/ask.py "熬夜对血压有影响吗" --mode hybrid --show-evidence
    python scripts/ask.py "高血压有什么症状" "糖尿病不能吃什么"

账号来源（按顺序）：`--user/--password` → 环境变量 `ASK_USER/ASK_PASSWORD` →
`.env` 里 `AUTH_USERS` 的第一条 `user` 角色账号。
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _from_env_file() -> tuple[str, str] | None:
    """从 `.env` 的 AUTH_USERS 里取一个可登录账号。

    Args:
        None

    Returns:
        (用户名, 口令)；没有可用账号时返回 None。
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return None
    fallback: tuple[str, str] | None = None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("AUTH_USERS"):
            continue
        raw = stripped.split("=", 1)[1].strip().strip('"').strip("'")
        for entry in raw.split(","):
            parts = entry.split(":")
            if len(parts) != 3:
                continue
            username, password, role = (part.strip() for part in parts)
            if not username or not password:
                continue
            if role == "user":
                return username, password
            fallback = fallback or (username, password)
    return fallback


def _credentials(user: str | None, password: str | None) -> tuple[str, str] | None:
    """解析登录凭据。

    Args:
        user: 命令行给的用户名。
        password: 命令行给的口令。

    Returns:
        (用户名, 口令)；无从得知时返回 None。
    """
    if user and password:
        return user, password
    env_user, env_password = os.environ.get("ASK_USER"), os.environ.get("ASK_PASSWORD")
    if env_user and env_password:
        return env_user, env_password
    return _from_env_file()


def login(base: str, credentials: tuple[str, str], timeout: float) -> urllib.request.OpenerDirector | None:
    """登录并返回带 cookie 的 opener。

    Args:
        base: 服务地址。
        credentials: (用户名, 口令)。
        timeout: 超时秒数。

    Returns:
        带 CookieJar 的 opener；登录失败时返回 None。
    """
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    body = json.dumps(
        {"username": credentials[0], "password": credentials[1]}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/v1/auth/login",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=timeout):
            return opener
    except urllib.error.HTTPError as exc:
        print(f"登录失败：HTTP {exc.code} {exc.reason}", file=sys.stderr)
    except Exception as exc:
        print(f"登录失败：{type(exc).__name__}: {exc}", file=sys.stderr)
    return None


def ask(
    base: str,
    question: str,
    mode: str,
    timeout: float,
    opener: urllib.request.OpenerDirector | None = None,
) -> dict:
    """请求一次问答。

    Args:
        base: 服务地址。
        question: 问句。
        mode: 执行模式。
        timeout: 超时秒数。
        opener: 已登录的 opener；None 时匿名请求。

    Returns:
        响应字典；失败时含 `error` 字段。
    """
    body = json.dumps({"question": question, "mode": mode}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    send = opener.open if opener is not None else urllib.request.urlopen
    started = time.perf_counter()
    try:
        with send(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.reason}"}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    payload["_wall_ms"] = int((time.perf_counter() - started) * 1000)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单句提问")
    parser.add_argument("questions", nargs="+", help="问句，可给多个")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--mode", default="auto", help="auto / rag / graph / hybrid / agent")
    parser.add_argument("--timeout", type=float, default=180.0, help="单题超时秒数")
    parser.add_argument("--show-evidence", action="store_true", help="打印证据列表")
    parser.add_argument("--user", default=None, help="登录名；缺省从环境变量或 .env 取")
    parser.add_argument("--password", default=None, help="口令；缺省从环境变量或 .env 取")
    parser.add_argument("--no-login", action="store_true", help="跳过登录（服务端关闭鉴权时用）")
    args = parser.parse_args(argv)

    opener = None
    if not args.no_login:
        credentials = _credentials(args.user, args.password)
        if credentials is None:
            print("没有可用账号：请用 --user/--password，或设置 ASK_USER/ASK_PASSWORD。", file=sys.stderr)
            return 2
        opener = login(args.base, credentials, min(args.timeout, 30.0))
        if opener is None:
            return 2

    failed = 0
    for index, question in enumerate(args.questions, start=1):
        payload = ask(args.base, question, args.mode, args.timeout, opener)
        print("=" * 78)
        print(f"[{index}] {question}   mode={args.mode}")
        if payload.get("error"):
            print(f"  请求失败：{payload['error']}")
            failed += 1
            continue
        meta = payload.get("meta") or {}
        kinds = [item.get("kind") for item in payload.get("evidence") or []]
        print(
            f"  route={meta.get('route')} intent={payload.get('intent')} "
            f"status={payload.get('status')} {payload.get('_wall_ms')}ms "
            f"degraded={meta.get('degraded')} cached={meta.get('cached')}"
        )
        if meta.get("timings"):
            stages = "  ".join(f"{name}={value}ms" for name, value in meta["timings"].items())
            print(f"  耗时：{stages}")
        print(f"  证据：{'+'.join(kinds) or '无'}")
        if meta.get("notes"):
            print(f"  notes：{'；'.join(meta['notes'])}")
        print()
        for line in (payload.get("answer") or "").splitlines():
            print(f"  {line}")
        if args.show_evidence:
            print()
            for item in payload.get("evidence") or []:
                print(f"  - [{item.get('kind')}] {item.get('title')} {item.get('detail') or ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
