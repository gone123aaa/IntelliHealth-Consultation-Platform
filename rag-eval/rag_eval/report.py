"""报告输出：Markdown 摘要 + detail.json + raw_hits.json。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_eval.dataset import summarize_golden
from rag_eval.runner import EvalResult


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _flatten(info: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    for key, value in info.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(_flatten(value, prefix=f"{name}."))
        elif isinstance(value, (list, tuple)):
            rows.append((name, ", ".join(str(item) for item in value)))
        else:
            rows.append((name, value))
    return rows


def _snippet(text: str, limit: int = 60) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit] + "…"


def _group_table(groups: dict[str, dict[str, Any]], ks: tuple[int, ...]) -> list[str]:
    max_k = max(ks)
    header = ["分组", "题数", *[f"Recall@{k}" for k in ks], f"NDCG@{max_k}", "MRR"]
    lines = [
        "| " + " | ".join(header) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in header[2:]) + " |",
    ]
    ordered = sorted(groups.items(), key=lambda pair: (-pair[1]["count"], pair[0]))
    ordered = [pair for pair in ordered if pair[1]["count"] > 0]
    for name, stats in ordered:
        cells = [
            name,
            str(stats["count"]),
            *[_pct(stats.get(f"recall@{k}")) for k in ks],
            _pct(stats.get(f"ndcg@{max_k}")),
            _num(stats.get("mrr")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if not ordered:
        lines.append("| （无） | 0 | " + " | ".join("—" for _ in header[2:]) + " |")
    return lines


def render_markdown(result: EvalResult, *, max_failures: int | None = None) -> str:
    """把评测结果渲染成 Markdown 报告。

    Args:
        result: 评测结果。
        max_failures: 未完全召回清单最多展示几题；None 表示全部。

    Returns:
        Markdown 文本。
    """
    ks = result.ks
    max_k = max(ks)
    summary = summarize_golden(result.golden)
    lines: list[str] = ["# RAG 召回率评测报告", ""]

    lines += ["## 基本信息", "", "| 项 | 值 |", "| --- | --- |"]
    lines.append(f"| 生成时间 | {result.generated_at} |")
    lines.append(f"| 适配器 | {result.adapter_info.get('adapter', '—')} |")
    lines.append(f"| 变体 | {result.variant} |")
    lines.append(f"| 数据集版本 | {summary['dataset_version']} |")
    lines.append(f"| 题量 | 共 {summary['total']}（可答 {summary['answerable']}，无答案 {summary['unanswerable']}） |")
    lines.append(f"| K 值 | {', '.join(str(k) for k in ks)} |")
    lines.append(f"| top_k | {result.top_k} |")
    lines.append(f"| 检索总耗时 | {result.elapsed_s:.1f} s |")
    flat_info = _flatten(result.adapter_info)
    flat_keys = {key for key, _ in flat_info}
    for key, value in flat_info:
        if key in ("adapter",):
            continue
        lines.append(f"| {key} | {value} |")
    for key, value in result.golden.corpus_fingerprint.items():
        if key not in flat_keys and f"corpus.{key}" not in flat_keys:
            lines.append(f"| 黄金集语料指纹：{key} | {value} |")
    lines.append("")

    overall = result.overall
    lines += ["## 一、总体指标（仅可答题，宏平均）", ""]
    lines.append("| K | Recall@K（宏） | Recall@K（微） | Precision@K | NDCG@K |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for k in ks:
        lines.append(
            f"| {k} | {_pct(overall.get(f'recall@{k}'))} | {_pct(overall.get(f'micro_recall@{k}'))} | "
            f"{_pct(overall.get(f'precision@{k}'))} | {_pct(overall.get(f'ndcg@{k}'))} |"
        )
    lines.append("")
    lines.append(f"- MRR：{_num(overall.get('mrr'))}")
    lines.append(f"- 可答题数：{overall['count']}；检索异常题数：{overall['errors']}")
    lines.append("")

    lines += ["## 二、按题型统计", ""]
    lines += _group_table(result.by_category, ks)
    lines += ["", "## 三、按主题统计", ""]
    lines += _group_table(result.by_topic, ks)

    no_answer = result.no_answer
    lines += ["", "## 四、无答案题（知识库外）", ""]
    if no_answer["count"]:
        lines.append(f"- 题数：{no_answer['count']}")
        lines.append(f"- 仍有命中（被阈值放行）的题数：{no_answer['with_hits']}")
        lines.append(f"- 命中率（误召回率）：{_pct(no_answer['hit_rate'])}")
        lines.append(f"- 平均命中条数：{_num(no_answer['mean_hits'], 2)}")
        flagged = [row for row in result.results if not row.item.answerable and row.hits]
        if flagged:
            lines.append("")
            lines.append("| 题号 | 问题 | 命中数 | 首条命中（分数） |")
            lines.append("| --- | --- | ---: | --- |")
            for row in flagged:
                first = row.hits[0]
                lines.append(
                    f"| {row.item.id} | {row.item.question} | {len(row.hits)} | "
                    f"{first.chunk_id}（{_num(first.score)}） |"
                )
    else:
        lines.append("- 本数据集没有无答案题。")
    lines.append("")

    failures = [
        row
        for row in result.results
        if row.item.answerable and (row.error or (row.metrics.get(f"recall@{max_k}") or 0.0) < 1.0)
    ]
    failures.sort(
        key=lambda row: (
            row.metrics.get(f"recall@{max_k}") if row.metrics.get(f"recall@{max_k}") is not None else -1.0,
            row.item.id,
        )
    )
    lines += [f"## 五、未完全召回的问题（Recall@{max_k} < 1 或异常）", ""]
    if not failures:
        lines.append("- 全部可答题在 top_k 内都召回了全部标准相关块。")
    else:
        shown = failures if max_failures is None else failures[:max_failures]
        for row in shown:
            recall = row.metrics.get(f"recall@{max_k}")
            missing = "、".join(row.missing_ids) if row.missing_ids else "无"
            lines.append(f"### {row.item.id}　{row.item.question}")
            lines.append("")
            lines.append(
                f"- Recall@{max_k}：{_pct(recall)}；缺失标准块：{missing}；耗时 {row.elapsed_ms:.0f} ms"
            )
            if row.error:
                lines.append(f"- 异常：{row.error}")
            if not row.hits:
                lines.append("- 检索结果：无命中")
            else:
                lines.append("- 检索结果：")
                for hit in row.hits:
                    meta = []
                    if hit.source:
                        meta.append(hit.source)
                    if hit.page:
                        meta.append(f"第{hit.page}页")
                    meta_text = "，".join(meta)
                    lines.append(
                        f"  {hit.rank}. `{hit.chunk_id}`（{_num(hit.score)}）"
                        f"{' ' + meta_text if meta_text else ''} — {_snippet(hit.text)}"
                    )
            lines.append("")
        if max_failures is not None and len(failures) > max_failures:
            lines.append(f"（共 {len(failures)} 题未完全召回，仅展示前 {max_failures} 题，完整列表见 detail.json）")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def result_to_detail(result: EvalResult) -> dict[str, Any]:
    """构造 detail.json 的内容。"""
    return {
        "generated_at": result.generated_at,
        "adapter": result.adapter_info,
        "variant": result.variant,
        "ks": list(result.ks),
        "top_k": result.top_k,
        "dataset_version": result.golden.dataset_version,
        "dataset_note": result.golden.note,
        "corpus_fingerprint": dict(result.golden.corpus_fingerprint),
        "elapsed_s": round(result.elapsed_s, 3),
        "overall": result.overall,
        "by_category": result.by_category,
        "by_topic": result.by_topic,
        "no_answer": result.no_answer,
        "questions": [
            {
                "id": row.item.id,
                "question": row.item.question,
                "category": row.item.category,
                "topic": row.item.topic,
                "answerable": row.item.answerable,
                "relevant_chunk_ids": list(row.item.relevant_chunk_ids),
                "retrieved_ids": [hit.chunk_id for hit in row.hits],
                "ranks": row.ranks,
                "missing_ids": row.missing_ids,
                "metrics": row.metrics,
                "elapsed_ms": round(row.elapsed_ms, 1),
                "error": row.error,
            }
            for row in result.results
        ],
    }


def result_to_raw_hits(result: EvalResult) -> list[dict[str, Any]]:
    """构造 raw_hits.json 的内容（逐题完整命中，便于排查与回放）。"""
    return [
        {
            "id": row.item.id,
            "question": row.item.question,
            "answerable": row.item.answerable,
            "error": row.error,
            "hits": [
                {
                    "rank": hit.rank,
                    "chunk_id": hit.chunk_id,
                    "score": hit.score,
                    "source": hit.source,
                    "page": hit.page,
                    "title": hit.title,
                    "text": hit.text,
                }
                for hit in row.hits
            ],
        }
        for row in result.results
    ]


def write_outputs(
    result: EvalResult,
    out_dir: str | Path,
    *,
    max_failures: int | None = None,
) -> dict[str, Path]:
    """写出报告与明细文件。

    Args:
        result: 评测结果。
        out_dir: 输出目录（不存在会自动创建）。
        max_failures: 报告里最多展示的失败题数。

    Returns:
        文件名 → 路径的字典（report_md / detail_json / raw_hits_json）。
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "report.md"
    detail_path = directory / "detail.json"
    raw_path = directory / "raw_hits.json"
    report_path.write_text(render_markdown(result, max_failures=max_failures), encoding="utf-8")
    detail_path.write_text(
        json.dumps(result_to_detail(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raw_path.write_text(
        json.dumps(result_to_raw_hits(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"report_md": report_path, "detail_json": detail_path, "raw_hits_json": raw_path}
