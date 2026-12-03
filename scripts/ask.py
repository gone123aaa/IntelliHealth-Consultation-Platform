"""单句提问：直接打 `/v1/chat`，把结论和证据打出来。

用途：人工抽检某一句在某个模式下的实际表现，不用起脚本跑整套题单。

用法：
    python scripts/ask.py "高血压吃什么药有副作用吗"
    python scripts/ask.py "熬夜对血压有影响吗" --mode hybrid --show-evidence
    python scripts/ask.py "高血压有什么症状" "糖尿病不能吃什么"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def ask(base: str, question: str, mode: str, timeout: float) -> dict:
    """请求一次问答。

    Args:
        base: 服务地址。
        question: 问句。
        mode: 执行模式。
        timeout: 超时秒数。

    Returns:
        响应字典；失败时含 `error` 字段。
    """
    body = json.dumps({"question": question, "mode": mode}).encode("utf-8")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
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
    args = parser.parse_args(argv)

    failed = 0
    for index, question in enumerate(args.questions, start=1):
        payload = ask(args.base, question, args.mode, args.timeout)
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
