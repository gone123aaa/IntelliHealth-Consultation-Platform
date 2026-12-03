"""四模式评测脚本。

用法：
    python -m scripts.eval_modes --modes rag,graph,hybrid,agent --set data/eval/golden_20.json --out var/eval

产出：
- `var/eval/report.md`   四模式 × 四指标的对比表，可直接贴进验收报告
- `var/eval/detail.json` 逐题逐模式的原始结果摘要，用于排查

指标（定义见 docs/07 第 11 节）：
- 证据命中率：期望证据类型与实测证据类型有交集的比例
- 有效回答率：status 为 ok 或 degraded 的比例
- 引用有效率：正文里的 [n] 都能落到实际文献证据上的比例
- 降级率：degraded=true 的比例
- 时延：服务端 elapsed_ms 的 P50 / P95
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 支持 `python scripts/eval_modes.py` 直接运行
    sys.path.insert(0, str(ROOT))

from contexts.medical_qa.interfaces.container import build_container  # noqa: E402

_CITATION = re.compile(r"\[(\d+)\]")


def load_set(path: Path) -> list[dict]:
    """读取黄金集。

    Args:
        path: JSON 文件路径。

    Returns:
        题目列表。

    Raises:
        SystemExit: 文件缺失或格式错误。
    """
    if not path.is_file():
        raise SystemExit(f"golden set not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items") or []
    if not items:
        raise SystemExit(f"golden set is empty: {path}")
    return items


def percent(numerator: int, denominator: int) -> str:
    """格式化为百分比。

    Args:
        numerator: 分子。
        denominator: 分母。

    Returns:
        形如 `85.0%` 的字符串；分母为 0 时返回 `—`。
    """
    if denominator <= 0:
        return "—"
    return f"{numerator * 100 / denominator:.1f}%"


def percentile(values: list[int], ratio: float) -> int:
    """按给定分位取整数（最近秩法）。

    Args:
        values: 样本，允许为空。
        ratio: 0~1 的分位。

    Returns:
        分位值；样本为空时返回 0。
    """
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[index]


def citation_ok(answer_text: str, doc_count: int) -> bool:
    """判断正文引用标记是否都落在文献证据范围内。

    Args:
        answer_text: 回答正文。
        doc_count: 文献证据条数。

    Returns:
        True 表示没有越界引用。
    """
    for raw in _CITATION.findall(answer_text or ""):
        try:
            index = int(raw)
        except ValueError:
            continue
        if index < 1 or index > doc_count:
            return False
    return True


def run_one(service, question: str, mode: str) -> dict:
    """跑一条题目并整理结果。

    Args:
        service: QAService 实例。
        question: 问题。
        mode: 模式字符串。

    Returns:
        结果摘要字典。
    """
    started = time.perf_counter()
    answer = service.answer(question, mode=mode)
    wall_ms = int((time.perf_counter() - started) * 1000)
    kinds = sorted({item.kind.value for item in answer.evidence})
    doc_count = sum(1 for item in answer.evidence if item.kind.value == "document")
    return {
        "status": answer.status.value,
        "route": answer.route.value if answer.route else None,
        "mode": answer.mode,
        "kinds": kinds,
        "evidence": len(answer.evidence),
        "doc_count": doc_count,
        "citation_ok": citation_ok(answer.text, doc_count),
        "degraded": bool(answer.degraded),
        "elapsed_ms": int(answer.elapsed_ms or wall_ms),
        "wall_ms": wall_ms,
        "notes": list(answer.notes),
        "trace": [call.tool for call in answer.trace],
        "timings": dict(answer.timings),
        "answer_head": (answer.text or "")[:120],
    }


def summarize(rows: list[dict], items: list[dict], modes: list[str]) -> list[dict]:
    """按模式汇总指标。

    Args:
        rows: 逐条结果（含 mode 字段）。
        items: 题目列表（含 expect）。
        modes: 参与统计的模式。

    Returns:
        每个模式一行的汇总字典列表。
    """
    expect_by_id = {item["id"]: set(item.get("expect") or []) for item in items}
    summary: list[dict] = []
    for mode in modes:
        subset = [row for row in rows if row["mode"] == mode]
        hits = sum(
            1
            for row in subset
            if expect_by_id.get(row["qid"]) and set(row["kinds"]) & expect_by_id[row["qid"]]
        )
        answered = sum(1 for row in subset if row["status"] in ("ok", "degraded"))
        cited = sum(1 for row in subset if row["citation_ok"])
        degraded = sum(1 for row in subset if row["degraded"])
        elapsed = [row["elapsed_ms"] for row in subset]
        summary.append(
            {
                "mode": mode,
                "n": len(subset),
                "hit": percent(hits, len(subset)),
                "answered": percent(answered, len(subset)),
                "citation": percent(cited, len(subset)),
                "degraded": percent(degraded, len(subset)),
                "p50": statistics.median(elapsed) if elapsed else 0,
                "p95": percentile(elapsed, 0.95),
                "avg_tools": round(
                    sum(len(row["trace"]) for row in subset) / len(subset), 1
                )
                if subset
                else 0,
            }
        )
    return summary


def render_report(summary: list[dict], rows: list[dict], items: list[dict]) -> str:
    """生成 markdown 报告。

    Args:
        summary: 汇总数据。
        rows: 逐条结果。
        items: 题目列表。

    Returns:
        markdown 文本。
    """
    lines = [
        "# 四模式评测报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 题目数：{len(items)}",
        f"- 请求总数：{len(rows)}",
        "",
        "## 指标对比",
        "",
        "| 模式 | 证据命中率 | 有效回答率 | 引用有效率 | 降级率 | P50(ms) | P95(ms) | 平均工具调用 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| `{row['mode']}` | {row['hit']} | {row['answered']} | {row['citation']} | "
            f"{row['degraded']} | {int(row['p50'])} | {row['p95']} | {row['avg_tools']} |"
        )

    lines += [
        "",
        "## 逐题结果",
        "",
        "| 题目 | 期望 | " + " | ".join(f"`{row['mode']}`" for row in summary) + " |",
        "| --- | --- | " + " | ".join("---" for _ in summary) + " |",
    ]
    by_key = {(row["qid"], row["mode"]): row for row in rows}
    for item in items:
        cells = []
        for row in summary:
            detail = by_key.get((item["id"], row["mode"]))
            if detail is None:
                cells.append("—")
                continue
            mark = "✅" if (set(detail["kinds"]) & set(item.get("expect") or [])) else "·"
            cells.append(f"{mark} {detail['status']}/{detail['elapsed_ms']}ms")
        lines.append(
            f"| {item['id']} {item['question']} | {'/'.join(item.get('expect') or [])} | "
            + " | ".join(cells)
            + " |"
        )

    lines += [
        "",
        "> ✅ 表示证据类型命中期望；`·` 表示未命中。时延为服务端 elapsed_ms。",
        "> 命中率按「期望类型与实测证据类型有交集」统计，不判断答案内容是否医学正确——",
        "> 后者需要人工抽检，脚本不臆造。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    """脚本入口。

    Returns:
        进程退出码。
    """
    parser = argparse.ArgumentParser(description="四模式评测")
    parser.add_argument("--modes", default="rag,graph,hybrid,agent")
    parser.add_argument("--set", default="data/eval/golden_20.json")
    parser.add_argument("--out", default="var/eval")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    args = parser.parse_args()

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    items = load_set((ROOT / args.set).resolve())
    if args.limit > 0:
        items = items[: args.limit]

    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    container = build_container()
    service = container.qa
    if service is None:
        raise SystemExit("qa service is not available")
    service.clear_cache()

    rows: list[dict] = []
    total = len(items) * len(modes)
    done = 0
    for mode in modes:
        for item in items:
            done += 1
            print(f"[{done}/{total}] {mode} {item['id']} {item['question']}", flush=True)
            try:
                result = run_one(service, item["question"], mode)
            except Exception as exc:  # 单题失败不应中断整轮评测
                result = {
                    "status": "exception",
                    "route": None,
                    "mode": mode,
                    "kinds": [],
                    "evidence": 0,
                    "doc_count": 0,
                    "citation_ok": False,
                    "degraded": True,
                    "elapsed_ms": 0,
                    "wall_ms": 0,
                    "notes": [f"{type(exc).__name__}: {exc}"],
                    "trace": [],
                    "timings": {},
                    "answer_head": "",
                }
            result["qid"] = item["id"]
            rows.append(result)

    summary = summarize(rows, items, modes)
    (out_dir / "report.md").write_text(render_report(summary, rows, items), encoding="utf-8")
    (out_dir / "detail.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nreport: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
