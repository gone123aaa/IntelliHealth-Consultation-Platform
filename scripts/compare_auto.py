"""AUTO_STRATEGY v0 / v1 的 A/B 对比脚本。

职责：
- 按题单逐题请求 `POST /v1/chat`（mode=auto），记录路由、证据、耗时与完整回答。
- 两次运行（改配置前后各一次）的结果合成为一份并排对照的 markdown，供人工判断。

为什么不能靠切 mode 偷懒：v0 的 auto 命中 AGENT 时调用 MultiHopAgent（DAG），
而 `mode=agent` 调用 AgentExecutor（工具调用），两者是不同实现。只有真翻
`AUTO_STRATEGY` 并重启，才是 v0 与 v1 的真实对比。

用法：
    python scripts/compare_auto.py --label v0 --save
    # 改 .env：AUTO_STRATEGY=v1，重启后端
    python scripts/compare_auto.py --label v1 --save --before v0
    # 生成并排对照
    python scripts/compare_auto.py --merge
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "data" / "eval" / "routing_probe.json"
OUT_DIR = ROOT / "data" / "eval" / "auto_ab"


def load_probe() -> list[dict]:
    """读取题单。

    Returns:
        题单条目列表。
    """
    return json.loads(PROBE_PATH.read_text(encoding="utf-8"))["items"]


def ask(base: str, question: str, timeout: float) -> dict:
    """请求一次问答。

    Args:
        base: 服务地址，如 http://127.0.0.1:8000。
        question: 问句。
        timeout: 超时秒数。

    Returns:
        响应字典；网络或 HTTP 失败时返回 `{"error": ...}`。
    """
    body = json.dumps({"question": question, "mode": "auto"}).encode("utf-8")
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
        return {"error": f"HTTP {exc.code}", "elapsed_ms": int((time.perf_counter() - started) * 1000)}
    except Exception as exc:  # 网络层失败都记下来，不中断整轮
        return {"error": f"{type(exc).__name__}: {exc}", "elapsed_ms": int((time.perf_counter() - started) * 1000)}
    payload["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    return payload


def run(base: str, label: str, timeout: float, save: bool) -> int:
    """跑完整个题单并（可选）落盘。

    Args:
        base: 服务地址。
        label: 本轮标签，如 v0 / v1。
        timeout: 单题超时秒数。
        save: 是否写入 data/eval/auto_ab/<label>.json。

    Returns:
        进程退出码；有任何一题出错则为 1。
    """
    cases = load_probe()
    results: list[dict] = []
    failures = 0
    for case in cases:
        started = time.perf_counter()
        payload = ask(base, case["question"], timeout)
        wall_ms = int((time.perf_counter() - started) * 1000)
        meta = payload.get("meta") or {}
        kinds = [item.get("kind") for item in payload.get("evidence") or []]
        record = {
            "id": case["id"],
            "group": case["group"],
            "changed": case["changed"],
            "question": case["question"],
            "route": meta.get("route"),
            "intent": meta.get("intent"),
            "status": payload.get("status"),
            "degraded": meta.get("degraded"),
            "cached": meta.get("cached"),
            "elapsed_ms": payload.get("elapsed_ms", wall_ms),
            "evidence": kinds,
            "notes": meta.get("notes") or [],
            "answer": payload.get("answer") or payload.get("error") or "",
            "error": payload.get("error"),
        }
        results.append(record)
        if record["error"]:
            failures += 1
        flag = "!" if record["error"] else " "
        print(
            f"{flag} {case['id']} {case['question']:<26} route={str(record['route']):<7} "
            f"status={str(record['status']):<12} {record['elapsed_ms']:>6}ms 证据={'+'.join(kinds) or '-'}"
        )
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"{label}.json"
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {path}")
    print(f"共 {len(results)} 题，失败 {failures} 题")
    return 1 if failures else 0


def _section(record: dict, side: str) -> str:
    """把一条结果渲染成 markdown 片段。

    Args:
        record: 单题结果。
        side: 侧别标签（v0 / v1）。

    Returns:
        markdown 文本。
    """
    if record is None:
        return f"**[{side}] 缺数据**\n"
    kinds = "+".join(record["evidence"]) or "-"
    head = (
        f"**[{side}]** route=`{record['route']}` status=`{record['status']}` "
        f"{record['elapsed_ms']}ms 证据={kinds} 意图=`{record['intent']}`"
    )
    notes = f"  notes: {'; '.join(record['notes'])}" if record["notes"] else ""
    body = (record["answer"] or "").strip() or "（空）"
    quoted = "\n".join(f"> {line}" for line in body.splitlines())
    return f"{head}{notes}\n\n{quoted}\n"


def merge() -> int:
    """合成并排对照 markdown。

    Returns:
        进程退出码；缺少任一侧数据时为 1。
    """
    v0_path = OUT_DIR / "v0.json"
    v1_path = OUT_DIR / "v1.json"
    if not v0_path.exists() or not v1_path.exists():
        missing = [p.name for p in (v0_path, v1_path) if not p.exists()]
        print(f"缺少数据：{', '.join(missing)}（先跑 --label v0 / --label v1 --save）")
        return 1

    v0 = {item["id"]: item for item in json.loads(v0_path.read_text(encoding="utf-8"))}
    v1 = {item["id"]: item for item in json.loads(v1_path.read_text(encoding="utf-8"))}
    cases = load_probe()

    lines: list[str] = [
        "# AUTO_STRATEGY v0 / v1 并排对照",
        "",
        "判断方法：同一题读两段回答，谁更能回答用户问题、谁更少露怯（答非所问 / 泛泛而谈 / 编造），记在「判断」一栏。",
        "",
        "两点读法提醒：",
        "",
        "1. 对照组（changed=false）路由应完全一致。纯模板路由（graph/direct）的答案也必须一字不差；"
        "走 agent 的对照组答案措辞会有出入，那是 LLM 采样温度 0.1 带来的非确定性，不是路由变化。",
        "2. 判断看**实质**——有没有答到点上、有没有编造、证据撑不撑得住结论，不要比措辞。",
        "",
        "| id | 问句 | v0 路由 | v1 路由 | 耗时 v0/v1 | 判断 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    hard: list[str] = []
    soft: list[str] = []
    template_routes = {"graph", "direct", "fallback"}
    for case in cases:
        a = v0.get(case["id"])
        b = v1.get(case["id"])
        route_a = a["route"] if a else "-"
        route_b = b["route"] if b else "-"
        ms = f"{a['elapsed_ms'] if a else '-'} / {b['elapsed_ms'] if b else '-'}"
        lines.append(f"| {case['id']} | {case['question']} | {route_a} | {route_b} | {ms} | |")
        if case["changed"] or not a or not b:
            continue
        if a["route"] != b["route"]:
            hard.append(f"{case['id']}（路由不一致：{a['route']} vs {b['route']}）")
        elif a["answer"] != b["answer"]:
            if a["route"] in template_routes:
                hard.append(f"{case['id']}（模板路由答案不一致）")
            else:
                soft.append(case["id"])

    lines.extend(["", "## 逐题对照", ""])
    for case in cases:
        a = v0.get(case["id"])
        b = v1.get(case["id"])
        tag = "（对照，应一致）" if not case["changed"] else "（v1 会改路由）"
        lines.append(f"### {case['id']} · {case['group']} {tag}")
        lines.append("")
        lines.append(f"**问句**：{case['question']}")
        lines.append("")
        lines.append(_section(a, "v0"))
        lines.append("")
        lines.append(_section(b, "v1"))
        lines.append("")
        lines.append("**判断**：")
        lines.append("")

    # 不写 compare.md：那份是人工评审报告，重跑不许覆盖
    output = OUT_DIR / "compare_auto.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写入 {output}")
    if soft:
        print(f"提示：对照组里这些题走 LLM 生成，答案措辞有出入（温度 0.1，非异常）→ {', '.join(soft)}")
    if hard:
        print(f"异常：{'; '.join(hard)}")
        return 1
    print("对照组路由全部一致，模板路由答案全部一致")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AUTO_STRATEGY v0/v1 的 A/B 对比")
    parser.add_argument("--label", help="本轮标签，如 v0 / v1")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--timeout", type=float, default=120.0, help="单题超时秒数")
    parser.add_argument("--save", action="store_true", help="把结果写入 data/eval/auto_ab/<label>.json")
    parser.add_argument("--merge", action="store_true", help="合成并排对照 markdown")
    args = parser.parse_args(argv)

    if args.merge:
        return merge()
    if not args.label:
        parser.error("需要 --label 或 --merge")
    return run(args.base, args.label, args.timeout, args.save)


if __name__ == "__main__":
    raise SystemExit(main())
