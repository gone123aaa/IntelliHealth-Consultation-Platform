"""命令行入口：evaluate / validate / catalog / info。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from rag_eval.adapters import AdapterError, create_adapter
from rag_eval.baseline import build_baseline, compare_to_baseline, load_baseline
from rag_eval.dataset import DatasetError, load_golden, summarize_golden
from rag_eval.report import write_outputs
from rag_eval.runner import run_evaluation


def _parse_ks(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--ks 格式应为逗号分隔的正整数，例如 1,3,5,10") from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("--ks 必须都是正整数")
    return values


def _parse_headers(values: Sequence[str] | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw in values or []:
        if ":" not in raw:
            raise SystemExit(f"--header 格式应为 'Name: Value'：{raw}")
        name, value = raw.split(":", 1)
        headers[name.strip()] = value.strip()
    return headers


def _adapter_from_args(args: argparse.Namespace) -> Any:
    options: dict[str, Any] = {
        "min_score": getattr(args, "min_score", None),
        "recall_top_k": getattr(args, "recall_top_k", None),
        "final_top_k": getattr(args, "final_top_k", None),
        "timeout": getattr(args, "timeout", None),
        "headers": _parse_headers(getattr(args, "header", None)),
        "project_root": getattr(args, "project_root", None),
    }
    return create_adapter(args.adapter, options=options)


def _cmd_validate(args: argparse.Namespace) -> int:
    golden = load_golden(args.set)
    summary = summarize_golden(golden)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    adapter = _adapter_from_args(args)
    info = adapter.describe()
    info["variants"] = list(adapter.variants)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _render_catalog_markdown(chunks: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# 块目录", "", f"共 {len(chunks)} 块。", ""]
    current_source = None
    current_page = None
    for chunk in chunks:
        source = chunk.get("source") or "（未知来源）"
        page = chunk.get("page") or 0
        if source != current_source:
            current_source = source
            current_page = None
            lines += [f"## {source}", ""]
        if page != current_page:
            current_page = page
            lines += [f"### 第 {page} 页", ""]
        title = chunk.get("title") or ""
        heading = f"#### `{chunk['chunk_id']}`"
        if title:
            heading += f"　{title}"
        lines += [heading, "", chunk.get("text", "").strip(), ""]
    return "\n".join(lines).rstrip() + "\n"


def _cmd_catalog(args: argparse.Namespace) -> int:
    adapter = _adapter_from_args(args)
    chunks = adapter.catalog()
    if args.format == "json":
        text = json.dumps(chunks, ensure_ascii=False, indent=2)
    else:
        text = _render_catalog_markdown(chunks)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"已导出 {len(chunks)} 块 → {out_path}")
    else:
        print(text)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    golden = load_golden(args.set)
    adapter = _adapter_from_args(args)
    variants = [part.strip() for part in (args.variant or adapter.variants[0]).split(",") if part.strip()]
    for variant in variants:
        if variant not in adapter.variants:
            raise SystemExit(f"适配器 {adapter.name} 不支持变体 {variant}，可选：{', '.join(adapter.variants)}")
    ks = _parse_ks(args.ks)
    top_k = args.top_k or max(ks)
    if top_k < max(ks):
        raise SystemExit(f"--top-k ({top_k}) 不能小于 --ks 的最大值 ({max(ks)})")

    out_root = Path(args.out) if args.out else None
    results_by_variant: dict[str, Any] = {}
    for variant in variants:
        def _progress(index: int, total: int, row: Any) -> None:
            flag = f" ERROR: {row.error}" if row.error else ""
            print(
                f"[{index}/{total}] {row.item.id} [{variant}] {row.elapsed_ms:.0f}ms "
                f"hits={len(row.hits)}{flag}",
                file=sys.stderr,
                flush=True,
            )

        result = run_evaluation(
            golden,
            adapter,
            variant,
            ks=ks,
            top_k=top_k,
            progress=_progress if args.verbose else None,
        )
        results_by_variant[variant] = result
        target = (out_root / variant) if (out_root and len(variants) > 1) else (out_root or Path("var/rag_eval") / variant)
        paths = write_outputs(result, target, max_failures=args.max_failures)
        overall = result.overall
        summary_bits = " ".join(f"Recall@{k}={_fmt(overall.get(f'recall@{k}'))}" for k in ks)
        print(f"[{variant}] 可答 {overall['count']} 题，异常 {overall['errors']} 题；{summary_bits}")
        print(f"[{variant}] 报告：{paths['report_md']}")

    if getattr(args, "save_baseline", None):
        baseline_payload = build_baseline(results_by_variant)
        baseline_path = Path(args.save_baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(
            json.dumps(baseline_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"基线已保存：{baseline_path}（变体：{', '.join(baseline_payload['variants'])}）")

    gate_failed = False
    if getattr(args, "baseline", None):
        try:
            baseline_payload = load_baseline(args.baseline)
        except ValueError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2
        rows, violations = compare_to_baseline(
            results_by_variant, baseline_payload, tolerance=float(args.max_drop)
        )
        print(f"基线对比（容差 ±{args.max_drop * 100:.1f}pp）：")
        for row in rows:
            mark = "OK  " if row["ok"] else "FAIL"
            diff = "—" if row["diff"] is None else f"{row['diff'] * 100:+.1f}pp"
            note = f"  {row['note']}" if row.get("note") else ""
            print(
                f"  [{mark}] {row['variant']}.{row['metric']}: 基线 {_fmt_metric(row['metric'], row['baseline'])} "
                f"→ 当前 {_fmt_metric(row['metric'], row['current'])} （{diff}）{note}"
            )
        if violations:
            gate_failed = True
            print(f"门禁结果：失败（{len(violations)} 项超出容差）", file=sys.stderr)
            for row in violations:
                print(f"  - {row['variant']}.{row['metric']}: {row.get('note', '')}", file=sys.stderr)
        else:
            print("门禁结果：通过")
    return 1 if gate_failed else 0


def _fmt_metric(metric: str, value: Any) -> str:
    """按指标类型格式化数值。"""
    if value is None:
        return "—"
    if metric == "errors":
        return str(value)
    if metric in ("mrr", "no_answer_mean_hits"):
        return f"{float(value):.3f}"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_eval",
        description="独立 RAG 检索召回率评测：Recall@K / Precision@K / MRR / NDCG@K",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--adapter", required=True, help="xinglin | jsonl:<文件> | http(s)://... | python:模块:函数")
        p.add_argument("--min-score", type=float, default=None, help="覆盖线上相似度阈值（仅 xinglin online）")
        p.add_argument("--recall-top-k", type=int, default=None, help="覆盖单路召回条数（仅 xinglin）")
        p.add_argument("--final-top-k", type=int, default=None, help="覆盖最终返回条数（仅 xinglin）")
        p.add_argument("--timeout", type=float, default=None, help="HTTP 超时秒数")
        p.add_argument("--header", action="append", default=None, help="HTTP 请求头，格式 'Name: Value'，可重复")
        p.add_argument("--project-root", default=None, help="主项目根目录（xinglin 适配器，默认自动查找）")

    p_eval = sub.add_parser("evaluate", help="读取黄金集并执行评测")
    p_eval.add_argument("--set", required=True, help="黄金集 JSON 文件")
    add_common(p_eval)
    p_eval.add_argument("--variant", default=None, help="适配器变体，可用逗号分隔多个（xinglin: online,raw,bm25）")
    p_eval.add_argument("--ks", default="1,3,5,10", help="逗号分隔的 K 值，默认 1,3,5,10")
    p_eval.add_argument("--top-k", type=int, default=None, help="每题取回条数，默认 max(ks)")
    p_eval.add_argument("--out", default=None, help="输出目录，默认 var/rag_eval/<variant>")
    p_eval.add_argument("--max-failures", type=int, default=None, help="报告里最多展示多少条未召回案例")
    p_eval.add_argument("--baseline", default=None, help="基线 JSON；对比并做回归门禁，退化超过容差时退出码 1")
    p_eval.add_argument("--max-drop", type=float, default=0.02, help="基线对比容差（绝对比例，默认 0.02 = 2pp）")
    p_eval.add_argument("--save-baseline", default=None, help="把本次结果保存为基线 JSON")
    p_eval.add_argument("--verbose", action="store_true", help="逐题打印进度到 stderr")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_val = sub.add_parser("validate", help="校验黄金集格式并打印概况")
    p_val.add_argument("--set", required=True, help="黄金集 JSON 文件")
    p_val.set_defaults(func=_cmd_validate)

    p_cat = sub.add_parser("catalog", help="导出可检索块目录（供人工标注相关 Chunk ID）")
    p_cat.add_argument("--adapter", required=True)
    p_cat.add_argument("--out", default=None, help="输出文件；不填则打印到标准输出")
    p_cat.add_argument("--format", choices=("md", "json"), default="md")
    p_cat.add_argument("--project-root", default=None)
    p_cat.set_defaults(func=_cmd_catalog, min_score=None, recall_top_k=None, final_top_k=None, timeout=None, header=None)

    p_info = sub.add_parser("info", help="打印适配器配置快照")
    p_info.add_argument("--adapter", required=True)
    p_info.add_argument("--project-root", default=None)
    p_info.set_defaults(func=_cmd_info, min_score=None, recall_top_k=None, final_top_k=None, timeout=None, header=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return args.func(args)
    except (DatasetError, AdapterError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
