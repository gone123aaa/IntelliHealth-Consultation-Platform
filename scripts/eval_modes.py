"""四模式评测脚本。

用法：
    python -m scripts.eval_modes --modes rag,graph,hybrid,agent --set data/eval/golden_50.json --out var/eval
    python -m scripts.eval_modes --modes graph --no-judge --limit 5   # 省 token 的快速回归

产出：
- `var/eval/report.md`   四模式 × 多指标的对比表，可直接贴进验收报告
- `var/eval/detail.json` 逐题逐模式的原始结果摘要，用于排查

指标（定义见 `docs/09_RAG全流程.md` 与 `docs/10_双路与Agent全流程.md`）：
- 证据命中率：期望证据类型与实测证据类型有交集的比例
- 有效回答率：status 为 ok 或 degraded 的比例
- 引用有效率：正文里的 [n] 都能落到实际文献证据上的比例
- 降级率：degraded=true 的比例
- 拦截数：被事实护栏拦下的题数（正文换成说明、原答案不展示）
- 时延：服务端 elapsed_ms 的 P50 / P95
- 关键事实命中率：题目 `key_facts` 在答案里出现的比例（字符串包含，宽松匹配）
- 判分：LLM-as-judge，对照 `reference` 给 0–1 分；`--no-judge` 时跳过
- 拒答正确率：「知识库外」类题目返回 insufficient/error 或明确说没有依据的比例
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

from contexts.medical_qa.infrastructure.config import get_settings  # noqa: E402
from contexts.medical_qa.infrastructure.llm import DeepSeekLLM  # noqa: E402
from contexts.medical_qa.interfaces.container import build_container  # noqa: E402

_CITATION = re.compile(r"\[(\d+)\]")

# 拒答/说明依据不足的措辞：用于「知识库外」题目的判定
_REFUSAL = re.compile(r"(没有找到|未找到|没有检索到|无法|不能回答|超出|没有相关|无法据此|建议(咨询|查阅))")

_JUDGE_SYSTEM = (
    "你是医学问答的评分员。对照参考答案判断待评答案的覆盖程度，"
    "只输出 JSON：{\"score\": 0到1的小数, \"missing\": [缺失的关键点], \"verdict\": \"ok|partial|wrong\"}。"
    "只看答案是否覆盖了参考里的关键事实，不评价文风；答案超出参考但正确的部分不扣分。"
)

# 每个模式承诺的证据类型：分母只算它「该答」的题，None 表示不设限
MODE_SCOPE: dict[str, set[str] | None] = {
    "rag": {"document"},
    "graph": {"graph"},
    "hybrid": None,
    "agent": None,
    "auto": None,
}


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


def key_fact_hits(text: str, facts: list[str]) -> tuple[int, int]:
    """统计关键事实在答案里的命中数（字符串包含，宽松匹配）。

    Args:
        text: 答案正文。
        facts: 关键事实列表。

    Returns:
        `(命中数, 总数)`；没有关键事实时返回 `(0, 0)`。
    """
    if not facts:
        return 0, 0
    body = text or ""
    return sum(1 for fact in facts if fact and fact in body), len(facts)


def _parse_json(raw: str) -> dict | None:
    """从模型输出里取出 JSON 对象（容忍 ```json 包裹与前后废话）。"""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def judge_answer(llm, item: dict, text: str) -> dict | None:
    """用 LLM 对照参考答案给一条回答打分。

    Args:
        llm: 具备 `complete(system, user, temperature=...)` 的模型。
        item: 题目（含 reference / key_facts）。
        text: 待评答案。

    Returns:
        `{"score": float, "missing": [...], "verdict": str}`；跳过或解析失败返回 None。
    """
    reference = item.get("reference") or ""
    if not reference or llm is None:
        return None
    user = (
        f"【问题】{item['question']}\n"
        f"【参考答案】{reference}\n"
        f"【关键事实】{'、'.join(item.get('key_facts') or []) or '（无）'}\n"
        f"【待评答案】{(text or '')[:1200]}\n"
    )
    try:
        raw = llm.complete(_JUDGE_SYSTEM, user, temperature=0.0)
    except Exception:  # 判分失败不能拖垮整轮评测
        return None
    payload = _parse_json(raw)
    if not payload:
        return None
    try:
        score = float(payload.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    return {
        "score": max(0.0, min(1.0, score)),
        "missing": list(payload.get("missing") or [])[:5],
        "verdict": str(payload.get("verdict") or ""),
    }


def run_one(service, item: dict, mode: str, *, judge=None) -> dict:
    """跑一条题目并整理结果。

    Args:
        service: QAService 实例。
        item: 题目（含 id / question / key_facts）。
        mode: 模式字符串。
        judge: 可选的判分函数 `judge(item, text) -> dict | None`。

    Returns:
        结果摘要字典。
    """
    started = time.perf_counter()
    answer = service.answer(item["question"], mode=mode)
    wall_ms = int((time.perf_counter() - started) * 1000)
    kinds = sorted({item_.kind.value for item_ in answer.evidence})
    doc_count = sum(1 for item_ in answer.evidence if item_.kind.value == "document")
    facts_hit, facts_total = key_fact_hits(answer.text, list(item.get("key_facts") or []))
    judged = judge(item, answer.text) if judge else None
    refused = answer.status.value in ("insufficient", "error") or bool(_REFUSAL.search(answer.text or ""))
    return {
        "status": answer.status.value,
        "route": answer.route.value if answer.route else None,
        "mode": answer.mode,
        "kinds": kinds,
        "evidence": len(answer.evidence),
        "doc_count": doc_count,
        "citation_ok": citation_ok(answer.text, doc_count),
        "degraded": bool(answer.degraded),
        "blocked": bool(answer.blocked),
        "elapsed_ms": int(answer.elapsed_ms or wall_ms),
        "wall_ms": wall_ms,
        "facts_hit": facts_hit,
        "facts_total": facts_total,
        "judge_score": judged["score"] if judged else None,
        "judge_verdict": judged["verdict"] if judged else None,
        "refused": refused,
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
    type_by_id = {item["id"]: (item.get("type") or item.get("category") or "") for item in items}
    summary: list[dict] = []
    for mode in modes:
        subset = [row for row in rows if row["mode"] == mode]
        # 分母要按「这个模式承诺的证据类型」算：把「期望图谱」的题放进 rag 的分母，
        # 会得出「rag 检索很差」的结论，而真正的原因是这些题它结构上就答不了
        scope = MODE_SCOPE.get(mode)
        scoped = [
            row for row in subset if scope is None or (expect_by_id.get(row["qid"], set()) & scope)
        ]
        hits = sum(
            1
            for row in subset
            if expect_by_id.get(row["qid"]) and set(row["kinds"]) & expect_by_id[row["qid"]]
        )
        scoped_hits = sum(
            1
            for row in scoped
            if set(row["kinds"]) & expect_by_id.get(row["qid"], set())
        )
        answered = sum(1 for row in subset if row["status"] in ("ok", "degraded"))
        cited = sum(1 for row in subset if row["citation_ok"])
        degraded = sum(1 for row in subset if row["degraded"])
        blocked = sum(1 for row in subset if row.get("blocked"))
        elapsed = [row["elapsed_ms"] for row in subset]
        facts_hit = sum(row["facts_hit"] for row in subset)
        facts_total = sum(row["facts_total"] for row in subset)
        judged = [row["judge_score"] for row in subset if row.get("judge_score") is not None]
        outside = [row for row in subset if type_by_id.get(row["qid"]) == "知识库外"]
        refused = sum(1 for row in outside if row["refused"])
        summary.append(
            {
                "mode": mode,
                "n": len(subset),
                "hit": percent(hits, len(subset)),
                "scope_n": len(scoped),
                "scoped": percent(scoped_hits, len(scoped)) if scoped else "—",
                "answered": percent(answered, len(subset)),
                "citation": percent(cited, len(subset)),
                "degraded": percent(degraded, len(subset)),
                "blocked": blocked,
                "facts": percent(facts_hit, facts_total),
                "judge": f"{sum(judged) / len(judged):.2f}" if judged else "—",
                "refuse": percent(refused, len(outside)) if outside else "—",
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
        "| 模式 | 证据命中率（全题） | 本模式承诺范围 | 有效回答率 | 引用有效率 | 降级率 | 拦截数 | 关键事实 | 判分 | 拒答正确 | P50(ms) | P95(ms) | 平均工具调用 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| `{row['mode']}` | {row['hit']} | {row['scoped']}（{row['scope_n']} 题） | "
            f"{row['answered']} | {row['citation']} | "
            f"{row['degraded']} | {row['blocked']} | {row['facts']} | {row['judge']} | {row['refuse']} | "
            f"{int(row['p50'])} | {row['p95']} | {row['avg_tools']} |"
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
            extra = f" j{detail['judge_score']:.1f}" if detail.get("judge_score") is not None else ""
            cells.append(f"{mark} {detail['status']}/{detail['elapsed_ms']}ms{extra}")
        lines.append(
            f"| {item['id']} {item['question']} | {'/'.join(item.get('expect') or [])} | "
            + " | ".join(cells)
            + " |"
        )

    lines += [
        "",
        "> ✅ 表示证据类型命中期望；`·` 表示未命中。时延为服务端 elapsed_ms。",
        "> `证据命中率（全题）` 的分母是全部题目；`本模式承诺范围` 只算该模式承诺的证据类型",
        "> （rag 只算期望文献的题、graph 只算期望图谱的题，hybrid/agent 不设限）。",
        "> 看单一模式的检索能力请用后者，全题口径会把「结构上答不了」的题算成「检索失败」。",
        "> `关键事实` 是答案里出现 key_facts 的比例（字符串包含，宽松）；`判分` 是 LLM 对照 reference 的 0–1 分；",
        "> `拒答正确` 只在「知识库外」题目上统计，口径是 status 为 insufficient/error 或明确说明没有依据。",
        "> 证据命中率只判断「有没有取到期望类型的证据」，不判断答案医学正确——后者由判分与人工抽检负责。",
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
    parser.add_argument("--set", default="data/eval/golden_50.json")
    parser.add_argument("--out", default="var/eval")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    parser.add_argument("--no-judge", action="store_true", help="跳过 LLM 判分（省 token）")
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

    judge = None
    if not args.no_judge:
        llm = DeepSeekLLM(get_settings())

        def judge(item: dict, text: str):
            return judge_answer(llm, item, text)

    rows: list[dict] = []
    total = len(items) * len(modes)
    done = 0
    for mode in modes:
        for item in items:
            done += 1
            print(f"[{done}/{total}] {mode} {item['id']} {item['question']}", flush=True)
            try:
                result = run_one(service, item, mode, judge=judge)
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
                    "facts_hit": 0,
                    "facts_total": len(item.get("key_facts") or []),
                    "judge_score": None,
                    "judge_verdict": None,
                    "refused": False,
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
