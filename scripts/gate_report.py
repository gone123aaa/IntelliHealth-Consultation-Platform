"""图谱资格门槛的灰度报告：读 app.db，看模板覆盖率、拒答率与「会拦什么」。

用途（docs/08 §9、§13.8）：
- 灰度期（graph_recall_gate=1，影子模式）每天跑一次，确认「如果开启会拦掉哪些问题」；
- 开启后（gate=2）用来核对拒答率与模板覆盖率没有退化；
- agent 的生成通道上线后，用 --mode agent 单独看它的路径分布与锚定丢弃条数。

用法：
    python scripts/gate_report.py                # 最近 5 天，graph + hybrid
    python scripts/gate_report.py --days 1       # 只看今天
    python scripts/gate_report.py --mode agent   # 只看 agent 的图谱轨迹
    python scripts/gate_report.py --db var/app.db --limit 15
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

PATHS = ("template", "nl2cypher", "none")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        含 db / days / limit 的参数对象。
    """
    parser = argparse.ArgumentParser(description="图谱资格门槛灰度报告")
    parser.add_argument("--db", default="var/app.db", help="app.db 路径")
    parser.add_argument("--days", type=int, default=5, help="统计最近几天")
    parser.add_argument("--limit", type=int, default=10, help="样例条数上限")
    parser.add_argument(
        "--mode",
        default="graph,hybrid",
        help="要统计的模式，逗号分隔（graph,hybrid / agent / 全部）",
    )
    return parser.parse_args()


def load(path: Path, since: str, modes: tuple[str, ...]) -> list[sqlite3.Row]:
    """读取时间窗口内的图谱问答记录。

    Args:
        path: app.db 路径。
        since: ISO 时间下界（UTC）。
        modes: 要纳入统计的模式；空元组表示不限模式。

    Returns:
        记录行列表；表或列不存在时返回空列表。
    """
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    where = "ts >= ?"
    params: list[object] = [since]
    if modes:
        where += f" AND mode IN ({', '.join('?' for _ in modes)})"
        params.extend(modes)
    try:
        return conn.execute(
            "SELECT ts, mode, status, intent, graph_path, gate, elapsed_ms, question, answer"
            f" FROM qa_record WHERE {where} ORDER BY ts DESC",
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        # 旧库没有 graph_path / gate 列：说明还没跑过带门槛的版本
        return []
    finally:
        conn.close()


def percentile(values: list[int], ratio: float) -> int:
    """取分位数（无插值）。

    Args:
        values: 耗时毫秒列表。
        ratio: 0~1 的分位。

    Returns:
        对应分位的整数毫秒；空列表返回 0。
    """
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[index]


def main() -> None:
    """打印报告。"""
    args = parse_args()
    modes = tuple(m.strip() for m in args.mode.split(",") if m.strip() and m.strip() != "全部")
    since = (datetime.now(timezone.utc) - timedelta(days=max(1, args.days))).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    rows = load(Path(args.db), since, modes)
    if not rows:
        print(f"没有可统计的记录（{args.db}，最近 {args.days} 天，mode={args.mode}）")
        return

    total = len(rows)
    paths = Counter(row["graph_path"] or "（旧记录）" for row in rows)
    gates = Counter(row["gate"] or "-" for row in rows)
    statuses = Counter(row["status"] for row in rows)
    graph_answers = [row for row in rows if row["graph_path"] in PATHS]
    template = sum(1 for row in rows if row["graph_path"] == "template")
    nl2 = sum(1 for row in rows if row["graph_path"] == "nl2cypher")
    refused = sum(1 for row in rows if row["status"] == "insufficient")
    would_block = [row for row in rows if (row["gate"] or "").startswith("shadow:")]

    print(f"窗口：最近 {args.days} 天，共 {total} 条（mode={args.mode}）")
    print(f"模板覆盖率：{template}/{len(graph_answers) or 1} = "
          f"{template / (len(graph_answers) or 1):.0%}")
    print(f"NL2Cypher 占比：{nl2}/{len(graph_answers) or 1} = {nl2 / (len(graph_answers) or 1):.0%}")
    print(f"拒答率（insufficient）：{refused}/{total} = {refused / total:.0%}")
    print(f"耗时 p50/p90：{percentile([r['elapsed_ms'] for r in rows], 0.5)} / "
          f"{percentile([r['elapsed_ms'] for r in rows], 0.9)} ms")
    print()
    print("按路径：", dict(paths))
    print("按状态：", dict(statuses))
    print("按判定：", dict(gates))
    print()
    if would_block:
        reasons = Counter(row["gate"] for row in would_block)
        print(f"影子期会被拦下的问题：{len(would_block)} 条  {dict(reasons)}")
        for row in would_block[: args.limit]:
            print(f"  - [{row['gate']}] {row['question'][:40]} → {row['status']}")
    anchored_shadow = [row for row in rows if row["gate"] == "shadow:result_not_anchored"]
    if anchored_shadow:
        print(f"\n结果未锚定（影子）：{len(anchored_shadow)} 条，样例：")
        for row in anchored_shadow[: args.limit]:
            print(f"  - {row['question'][:40]} → {row['answer'][:40]}")

    # agent 的生成式通道：只看「结果被锚定校验丢弃」的，判断要不要收紧 entity 解析
    dropped = [row for row in rows if row["gate"] == "result_not_anchored"]
    if dropped:
        print(f"\n生成结果未锚定被丢弃：{len(dropped)} 条，样例：")
        for row in dropped[: args.limit]:
            print(f"  - [{row['mode']}] {row['question'][:40]}")


if __name__ == "__main__":
    main()
