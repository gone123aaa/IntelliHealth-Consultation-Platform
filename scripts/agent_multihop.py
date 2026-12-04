"""多跳工具链抽查：问题 → 工具链 → 答案摘要，一张表看完。

用途：工具一改（增删、改描述），模型的行为就变；命中率不会动，但“先查什么、跳几跳”
会变。这个脚本就是盯这件事的。

用法：
    python scripts/agent_multihop.py                 # 走 agent 模式
    python scripts/agent_multihop.py --mode hybrid   # 对照双路
    python scripts/agent_multihop.py --live          # 打已在运行的服务
    python scripts/agent_multihop.py --out var/agent_multihop.md  # 默认即此

默认打服务（需要服务已启动、`.env` 里有账号）。输出同时写到 `var/agent_multihop.md`。
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "eval" / "multihop_8.json"


def credentials() -> tuple[str, str]:
    """从 .env 的 AUTH_USERS 取第一个 user 角色账号。"""
    env_path = ROOT / ".env"
    if not env_path.exists():
        raise SystemExit("找不到 .env")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("AUTH_USERS"):
            continue
        raw = stripped.split("=", 1)[1].strip().strip('"').strip("'")
        for entry in raw.split(","):
            parts = [part.strip() for part in entry.split(":")]
            if len(parts) == 3 and parts[2] == "user":
                return parts[0], parts[1]
    raise SystemExit(".env 里没有 user 角色账号")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多跳工具链抽查")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--mode", default="agent", help="agent / hybrid / rag / graph")
    parser.add_argument("--out", default="var/agent_multihop.md", help="报告输出路径")
    parser.add_argument("--timeout", type=float, default=180.0, help="单题超时秒数")
    args = parser.parse_args(argv)

    items = json.loads(DATASET.read_text(encoding="utf-8"))
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def call(method: str, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            args.base.rstrip("/") + path,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method=method,
        )
        with opener.open(request, timeout=args.timeout) as response:
            raw = response.read().decode("utf-8")
        return json.loads(raw) if raw else {}

    user, password = credentials()
    call("POST", "/v1/auth/login", {"username": user, "password": password})
    call("DELETE", "/v1/conversations")

    lines: list[str] = [
        f"# 多跳工具链抽查（mode={args.mode}）",
        "",
        f"- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 题集：`data/eval/multihop_8.json`（{len(items)} 题）",
        "",
        "| # | 类型 | 问题 | status | 工具链 | 耗时 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    tool_counter: dict[str, int] = {}
    for item in items:
        started = time.perf_counter()
        try:
            data = call("POST", "/v1/chat", {"question": item["question"], "mode": args.mode})
        except urllib.error.HTTPError as exc:
            print(f"{item['id']} HTTP {exc.code}", file=sys.stderr)
            continue
        wall = int((time.perf_counter() - started) * 1000)
        meta = data.get("meta") or {}
        trace = meta.get("agent_trace") or []
        chain = " → ".join(
            f"{call_item['tool']}" + ("" if call_item.get("ok") else "(失败)") for call_item in trace
        ) or "（无工具调用）"
        for call_item in trace:
            tool_counter[call_item["tool"]] = tool_counter.get(call_item["tool"], 0) + 1
        lines.append(
            f"| {item['id']} | {item['kind']} | {item['question']} | {data['status']} | {chain} | {wall} ms |"
        )
        lines.append("")
        lines.append(f"**{item['id']} 答案**：{(data.get('answer') or '').replace(chr(10), ' ')[:420]}")
        if meta.get("notes"):
            lines.append(f"**notes**：{'；'.join(meta['notes'])}")
        lines.append("")

    lines.insert(4, f"- 工具调用统计：{json.dumps(tool_counter, ensure_ascii=False)}")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[: len(items) + 8]))
    print(f"\n报告已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
