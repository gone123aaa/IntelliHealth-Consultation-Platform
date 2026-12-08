"""分模式验收集的跑分脚本。

职责：
- 按 `data/eval/acceptance_20.json` 逐题、按题目声明的模式请求 `/v1/chat`，把每条结果按
  题目里的结构化断言判成 pass / fail，并输出一份 markdown 报告。
- 支持多轮题（`turns`）：同一 `conversation_id` 连发两条，断言落在最后一条的
  `resolved_question` 与正文上。
- 跑完删除本次新建的会话，避免撞上每账号 50 个会话的上限。

与 `scripts/eval_modes.py` 的分工：那个跑 golden_50 的横评（同一套题跑四模式、算证据命中率），
这个跑分模式验收（每个模式只跑自己的题、按能力断言判通过与否）。两者互不替代。

用法：
    python scripts/eval_acceptance.py
    python scripts/eval_acceptance.py --only a01 c01 --modes graph
    python scripts/eval_acceptance.py --repeat 3 --only R01 R12 H07 H14  # 重复跑看稳定性
    python scripts/eval_acceptance.py --render   # 按已有 records.json 重写报告，不请求服务
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ask import _credentials, login  # noqa: E402

_CITATION = re.compile(r"\[(\d+)\]")


def _post(
    opener: urllib.request.OpenerDirector,
    base: str,
    path: str,
    payload: dict | None,
    method: str = "POST",
    timeout: float = 180.0,
) -> tuple[int, dict]:
    """发一次请求。

    Args:
        opener: 已登录的 opener。
        base: 服务地址。
        path: 路径，如 `/v1/chat`。
        payload: 请求体；None 表示无请求体。
        method: HTTP 方法。
        timeout: 超时秒数。

    Returns:
        (状态码, 响应字典)；网络异常时状态码为 0。
    """
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base.rstrip('/')}{path}",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method=method,
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return response.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        return exc.code, {"detail": exc.reason}
    except Exception as exc:  # noqa: BLE001 - 网络异常要原样报进报告
        return 0, {"detail": f"{type(exc).__name__}: {exc}"}


def _ask(
    opener: urllib.request.OpenerDirector,
    base: str,
    question: str,
    mode: str,
    conversation_id: str | None,
    timeout: float,
    fresh: bool = False,
) -> tuple[int, dict]:
    """请求一次问答。

    Args:
        opener: 已登录的 opener。
        base: 服务地址。
        question: 问句。
        mode: 执行模式。
        conversation_id: 会话 id；首轮传 None 让服务端新建。
        timeout: 超时秒数。
        fresh: 跳过回答缓存；重复跑同一句时必须为 True，否则拿到的是缓存副本。

    Returns:
        (状态码, 响应字典)。
    """
    payload: dict = {"question": question, "mode": mode}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    if fresh:
        payload["fresh"] = True
    return _post(opener, base, "/v1/chat", payload, timeout=timeout)


def _evidence_count(payload: dict, kind: str) -> int:
    """数证据条数。

    Args:
        payload: 响应字典。
        kind: `graph` / `document` / `any`。

    Returns:
        匹配条数。
    """
    items = payload.get("evidence") or []
    if kind == "any":
        return len(items)
    return sum(1 for item in items if item.get("kind") == kind)


def _trace_count(payload: dict) -> int:
    """取 agent 工具调用次数。

    Args:
        payload: 响应字典。

    Returns:
        轨迹条数。
    """
    meta = payload.get("meta") or {}
    return len(meta.get("agent_trace") or [])


def _check(payload: dict, spec: dict) -> tuple[bool, str]:
    """按一条断言语义判定。

    Args:
        payload: 响应字典。
        spec: 断言字典，含 `kind` 与对应参数。

    Returns:
        (是否通过, 说明)。
    """
    kind = spec.get("kind")
    answer = str(payload.get("answer") or "")
    status = str(payload.get("status") or "")

    if kind == "status_in":
        return status in spec["values"], f"status={status}"
    if kind == "status_not_in":
        return status not in spec["values"], f"status={status}"
    if kind == "evidence_min":
        got = _evidence_count(payload, spec.get("type", "any"))
        return got >= spec["min"], f"证据 {got} 条（要求 ≥{spec['min']}）"
    if kind == "evidence_max":
        got = _evidence_count(payload, spec.get("type", "any"))
        return got <= spec["max"], f"证据 {got} 条（要求 ≤{spec['max']}）"
    if kind == "contains_any":
        hit = [word for word in spec["values"] if word in answer]
        return bool(hit), f"命中 {hit}" if hit else f"未命中 {spec['values']}"
    if kind == "contains_all":
        missing = [word for word in spec["values"] if word not in answer]
        return not missing, f"缺 {missing}" if missing else "全中"
    if kind == "not_contains":
        hit = [word for word in spec["values"] if word in answer]
        return not hit, f"出现了不该有的 {hit}" if hit else "未出现"
    if kind == "min_tool_calls":
        got = _trace_count(payload)
        return got >= spec["value"], f"工具 {got} 次（要求 ≥{spec['value']}）"
    if kind == "max_tool_calls":
        got = _trace_count(payload)
        return got <= spec["value"], f"工具 {got} 次（要求 ≤{spec['value']}）"
    if kind == "citation_within_evidence":
        numbers = [int(match) for match in _CITATION.findall(answer)]
        total = len(payload.get("evidence") or [])
        if not numbers:
            return True, "正文无引用编号"
        return max(numbers) <= total, f"引用最大 [{max(numbers)}]，证据 {total} 条"
    if kind == "resolved_mentions":
        resolved = str(payload.get("resolved_question") or "")
        hit = [word for word in spec["values"] if word in resolved]
        return bool(hit) and resolved != str(payload.get("question") or ""), (
            f"改写为「{resolved[:40]}」" if resolved else "无 resolved_question"
        )
    return False, f"未知断言 {kind}"


def _run_item(
    opener: urllib.request.OpenerDirector,
    base: str,
    item: dict,
    mode: str,
    timeout: float,
    fresh: bool = False,
    repeat: int = 1,
    repeat_total: int = 1,
) -> dict:
    """跑一条题目在一个模式下，返回结果记录。

    Args:
        opener: 已登录的 opener。
        base: 服务地址。
        item: 题目字典。
        mode: 模式。
        timeout: 单次超时。
        fresh: 跳过回答缓存。
        repeat: 本次是第几次重复（从 1 开始）。
        repeat_total: 一共重复几次。

    Returns:
        含 question / status / evidence / 判定结论的字典。
    """
    turns = item.get("turns") or [item.get("question")]
    conversation_id: str | None = None
    started = time.perf_counter()
    payload: dict = {}
    code = 0
    transcript: list[dict] = []
    for index, turn in enumerate(turns, start=1):
        turn_started = time.perf_counter()
        code, payload = _ask(
            opener, base, turn, mode, conversation_id, timeout, fresh=fresh
        )
        transcript.append(
            {
                "question": turn,
                "code": code,
                "status": payload.get("status"),
                "answer": str(payload.get("answer") or ""),
                "resolved": str(payload.get("resolved_question") or ""),
                "elapsed_ms": int((time.perf_counter() - turn_started) * 1000),
            }
        )
        if code != 200:
            break
        conversation_id = payload.get("conversation_id") or conversation_id
        if index < len(turns):
            payload["question"] = turn
    elapsed = int((time.perf_counter() - started) * 1000)

    checks = [(_check(payload, spec), spec) for spec in item.get("checks", [])]
    blocked = bool((payload.get("meta") or {}).get("blocked"))
    state = item.get("state", "ready")
    if blocked and state == "ready":
        # 被事实护栏拦下不是「检索失败」，也不是「答错」：单列出来看拦截率
        state = "blocked"
    return {
        "id": item["id"],
        "mode": mode,
        "repeat": repeat,
        "repeat_total": repeat_total,
        "state": state,
        "blocked": blocked,
        "turns": turns,
        "transcript": transcript,
        "code": code,
        "conversation_id": conversation_id,
        "status": payload.get("status"),
        "answer": str(payload.get("answer") or ""),
        "evidence": _evidence_count(payload, "any"),
        "graph": _evidence_count(payload, "graph"),
        "document": _evidence_count(payload, "document"),
        "tools": _trace_count(payload),
        "resolved": str(payload.get("resolved_question") or ""),
        "notes": (payload.get("meta") or {}).get("notes") or [],
        "elapsed_ms": elapsed,
        "cached": bool((payload.get("meta") or {}).get("cached")),
        "detail": payload.get("detail"),
        "checks": [
            {"ok": ok, "why": why, "kind": spec.get("kind")}
            for (ok, why), spec in checks
        ],
        "passed": all(ok for (ok, _), _ in checks),
    }


def _short(text: str, limit: int) -> str:
    """压成表格单元：去换行、转义竖线、截断。

    Args:
        text: 原始文本。
        limit: 最大字符数。

    Returns:
        可放进 markdown 表格的单行文本。
    """
    flat = " ".join(str(text or "").split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _question(row: dict) -> str:
    """题目的展示文本；多轮用箭头连接。"""
    turns = row.get("turns") or []
    return " → ".join(str(turn) for turn in turns)


def _quote(text: str) -> list[str]:
    """把回答变成引用块，保留原有换行。"""
    body = (text or "（空）").rstrip()
    return [f"> {line}" if line.strip() else ">" for line in body.splitlines()]


def _aggregate(runs: list[dict]) -> dict:
    """把同一题同模式的多次重复合成一条汇总记录。

    Args:
        runs: 按重复顺序排列的结果记录。

    Returns:
        以第一次结果为底、补上 `state` / `passed` / `runs` 的汇总记录；
        多次结果不完全一致时 `state` 为 `unstable`。
    """
    states = [row.get("state") for row in runs]
    state = states[0] if states and len(set(states)) == 1 else "unstable"
    ready = [row for row in runs if row.get("state") == "ready"]
    merged = dict(runs[0])
    merged["state"] = state
    # 汇总后只有「每次都是 ready 且每次都过」才算通过
    merged["passed"] = bool(ready) and len(ready) == len(runs) and all(
        row.get("passed") for row in ready
    )
    merged["runs"] = runs
    merged["repeat_total"] = len(runs)
    merged["passed_runs"] = sum(1 for row in ready if row.get("passed"))
    merged["ready_runs"] = len(ready)
    return merged


def _group(records: list[dict]) -> list[dict]:
    """按「题号 + 模式」把重复结果归并，保持首次出现的顺序。

    Args:
        records: 单次结果记录列表。

    Returns:
        汇总记录列表。
    """
    buckets: dict[tuple[str, str], list[dict]] = {}
    for row in records:
        buckets.setdefault((row["id"], row["mode"]), []).append(row)
    return [_aggregate(runs) for runs in buckets.values()]


def _qa(lines: list[str], row: dict, mark: str) -> None:
    """写一条题目的问答详情。

    Args:
        lines: 报告行缓冲。
        row: 结果记录。
        mark: 结论符号。
    """
    lines.append(f"### {row['id']} / `{row['mode']}` — {mark}")
    lines.append("")
    total = int(row.get("repeat_total") or 1)
    if total > 1:
        if "runs" in row:
            lines.append(
                f"- 重复：{total} 次"
                + ("结果不一致" if row.get("state") == "unstable" else "结果一致")
            )
        else:
            lines.append(f"- 第 {row.get('repeat')}/{total} 次")
    turns = row.get("turns") or []
    if len(turns) <= 1:
        lines.append(f"- 问：{turns[0] if turns else '（无）'}")
    else:
        for index, turn in enumerate(turns, start=1):
            lines.append(f"- 第 {index} 轮问：{turn}")
    resolved = str(row.get("resolved") or "")
    if len(turns) > 1 and resolved and resolved not in turns:
        lines.append(f"- 改写：{resolved}")
    cached = "（缓存）" if row.get("cached") else ""
    lines.append(
        f"- 状态：{row['status']}；证据 {row['graph']}g/{row['document']}d；"
        f"工具 {row['tools']} 次；{row['elapsed_ms']} ms{cached}"
    )
    for check in row.get("checks") or []:
        if not check.get("ok"):
            lines.append(f"- ❌ `{check.get('kind')}`：{check.get('why')}")
    if row.get("notes"):
        lines.append(f"- notes：{'；'.join(map(str, row['notes']))[:300]}")
    transcript = row.get("transcript") or []
    if len(transcript) > 1:
        for index, turn in enumerate(transcript, start=1):
            lines.append(f"- 第 {index} 轮答（status={turn.get('status')}）：")
            lines.append("")
            lines.extend(_quote(turn.get("answer") or ""))
            lines.append("")
    else:
        lines.append("- 答：")
        lines.append("")
        lines.extend(_quote(row.get("answer") or ""))
        lines.append("")


def _report(records: list[dict], out: pathlib.Path) -> None:
    """写 markdown 报告：汇总、索引、按结论分组的完整问答。

    Args:
        records: 结果记录列表。
        out: 输出文件。
    """
    groups = _group(records)
    lines = ["# 分模式验收（mode_sets）", ""]
    modes = sorted({row["mode"] for row in groups})
    lines += [
        "## 汇总",
        "",
        "| 模式 | 通过 | 失败 | 不稳定 | 待修 | 拦截 | 需人工 | 拦截率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mode in modes:
        rows = [row for row in groups if row["mode"] == mode]
        passed = sum(1 for row in rows if row["state"] == "ready" and row["passed"])
        failed = sum(1 for row in rows if row["state"] == "ready" and not row["passed"])
        unstable = sum(1 for row in rows if row["state"] == "unstable")
        pending = sum(1 for row in rows if row["state"] == "pending-fix")
        blocked = sum(1 for row in rows if row["state"] == "blocked")
        manual = sum(1 for row in rows if row["state"] == "manual")
        rate = f"{blocked / len(rows):.0%}" if rows else "—"
        lines.append(
            f"| `{mode}` | {passed} | {failed} | {unstable} | {pending} | "
            f"{blocked} | {manual} | {rate} |"
        )

    lines += [
        "",
        "## 逐条",
        "",
        "| 题 | 模式 | 问 | 状态 | 结论 | 证据 | 工具 | 耗时 ms | 缓存 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in groups:
        total = int(row.get("repeat_total") or 1)
        if row["state"] == "unstable":
            mark = f"⚠️ {row.get('passed_runs', 0)}/{total}"
        elif row["state"] == "ready":
            mark = ("✅" if row["passed"] else "❌") + (
                f" {row.get('passed_runs', 0)}/{total}" if total > 1 else ""
            )
        elif row["state"] == "manual":
            mark = "👀"
        elif row["state"] == "blocked":
            mark = "🛡" + (f" {total}/{total}" if total > 1 else "")
        else:
            mark = "⏳"
        lines.append(
            f"| {row['id']} | `{row['mode']}` | {_short(_question(row), 36)} | {row['status']} | {mark} | "
            f"{row['graph']}g/{row['document']}d | {row['tools']} | {row['elapsed_ms']} | "
            f"{'命中' if row.get('cached') else '—'} |"
        )
    if any(row.get("cached") for row in records):
        lines += [
            "",
            "> 标「命中」的行命中了回答缓存（键为 `mode + 原始问句`，TTL 600 秒），"
            "耗时列是缓存读取时间，不代表真实推理耗时；回答内容仍是该题的缓存版。",
        ]

    sections = [
        ("未通过", lambda row: row["state"] == "ready" and not row["passed"], "❌"),
        ("结果不稳定", lambda row: row["state"] == "unstable", "⚠️"),
        ("待修（已知红）", lambda row: row["state"] == "pending-fix", "⏳"),
        ("被护栏拦下", lambda row: row["state"] == "blocked", "🛡"),
        ("需人工判读", lambda row: row["state"] == "manual", "👀"),
        ("通过", lambda row: row["state"] == "ready" and row["passed"], "✅"),
    ]
    for title, keep, mark in sections:
        lines += ["", f"## {title}", ""]
        rows = [row for row in groups if keep(row)]
        if not rows:
            lines.append("（无）")
            continue
        for row in rows:
            if row["state"] == "unstable":
                # 不稳定项把每次的结果和回答都摊开，方便看是哪一次变了
                for run in row.get("runs") or [row]:
                    _qa(lines, run, mark)
                continue
            _qa(lines, row, mark)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """入口。

    Args:
        argv: 命令行参数。

    Returns:
        进程退出码；全部 ready 题通过时为 0。
    """
    parser = argparse.ArgumentParser(description="分模式验收跑分")
    parser.add_argument("--set", default="data/eval/mode_sets.json")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default="var/acceptance/report.md")
    parser.add_argument("--only", nargs="*", default=None, help="只跑这些题号")
    parser.add_argument("--group", nargs="*", default=None, help="只跑这些分组（graph/rag/hybrid/agent/shared/extra）")
    parser.add_argument("--modes", nargs="*", default=None, help="覆盖题目声明的模式")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--repeat", type=int, default=1, help="每题重复次数；>1 时自动跳过回答缓存")
    parser.add_argument("--fresh", action="store_true", help="跳过回答缓存（单次跑也强制重新生成）")
    parser.add_argument("--records", default="var/acceptance/records.json", help="原始结果 JSON 路径")
    parser.add_argument("--render", action="store_true", help="不请求服务，只按已有 records JSON 重写报告")
    args = parser.parse_args(argv)

    if args.render:
        records = json.loads((ROOT / args.records).read_text(encoding="utf-8"))
        _report(records, ROOT / args.out)
        print(f"{ROOT / args.out}（render）", file=sys.stderr)
        return 0

    credentials = _credentials(None, None)
    if credentials is None:
        print("没有可用账号：设置 ASK_USER/ASK_PASSWORD 或在 .env 里配 AUTH_USERS", file=sys.stderr)
        return 2
    opener = login(args.base, credentials, 30.0)
    if opener is None:
        return 2

    dataset = json.loads((ROOT / args.set).read_text(encoding="utf-8"))
    if "groups" in dataset:
        items = [
            item
            for group in dataset["groups"]
            if not args.group or group["group"] in args.group
            for item in group["items"]
        ]
    else:
        items = dataset["items"]
    if args.only:
        wanted = set(args.only)
        items = [item for item in items if item["id"] in wanted]

    records: list[dict] = []
    repeats = max(1, args.repeat)
    # 重复跑必须绕过缓存，否则 N 次拿到的是同一份答案，稳定性结论是假的
    fresh = args.fresh or repeats > 1
    for item in items:
        modes = args.modes or item.get("modes") or ["agent"]
        for mode in modes:
            for run in range(1, repeats + 1):
                suffix = f" #{run}" if repeats > 1 else ""
                print(f"[{item['id']}] {mode}{suffix} …", file=sys.stderr, flush=True)
                record = _run_item(
                    opener,
                    args.base,
                    item,
                    mode,
                    args.timeout,
                    fresh=fresh,
                    repeat=run,
                    repeat_total=repeats,
                )
                records.append(record)
                # 每账号会话上限 50 个：跑一条删一条，多轮题在 _run_item 内部已共用同一会话
                if record["conversation_id"]:
                    _post(
                        opener,
                        args.base,
                        f"/v1/conversations/{record['conversation_id']}",
                        None,
                        method="DELETE",
                        timeout=20.0,
                    )

    out = ROOT / args.out
    records_path = ROOT / args.records
    records_path.parent.mkdir(parents=True, exist_ok=True)
    records_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(records, out)
    groups = _group(records)
    ready = [row for row in groups if row["state"] == "ready"]
    failed = [row for row in ready if not row["passed"]]
    unstable = [row for row in groups if row["state"] == "unstable"]
    print(
        f"{out}  records={records_path}  ready={len(ready)} failed={len(failed)} "
        f"unstable={len(unstable)}",
        file=sys.stderr,
    )
    return 0 if not failed and not unstable else 1


if __name__ == "__main__":
    raise SystemExit(main())
