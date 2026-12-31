"""基线快照与回归门禁。

基线 JSON 结构示例：

```json
{
  "dataset_version": "v1.2",
  "generated_at": "2026-12-31T...",
  "variants": {
    "online": {
      "count": 69,
      "ks": [1, 3, 5, 6, 10],
      "metrics": {
        "recall@1": 0.478,
        "recall@10": 0.928,
        "mrr": 0.678,
        "no_answer_hit_rate": 0.2,
        "no_answer_mean_hits": 0.2,
        "errors": 0
      }
    }
  }
}
```

门禁规则：召回/排序类指标下降超过容差（默认 0.02，即 2 个百分点）判失败；
无答案题命中率/误召回条数与 errors 上升超过容差判失败；数据集版本不一致判失败。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _is_lower_better(metric: str) -> bool:
    """越低越好的指标：无答案题命中/条数与报错数。"""
    return metric == "errors" or metric.startswith("no_answer")


def snapshot_result(result: Any) -> dict[str, Any]:
    """把一次 EvalResult 摘要为基线中的变体条目。

    Args:
        result: runner.EvalResult。

    Returns:
        {"count", "ks", "metrics"}。
    """
    metrics: dict[str, Any] = {}
    for key, value in result.overall.items():
        if key in ("count", "unanswerable", "errors"):
            continue
        metrics[key] = value
    metrics["errors"] = result.overall.get("errors", 0)
    no_answer = result.no_answer or {}
    metrics["no_answer_hit_rate"] = no_answer.get("hit_rate")
    metrics["no_answer_mean_hits"] = no_answer.get("mean_hits")
    return {
        "count": result.overall.get("count"),
        "ks": list(result.ks),
        "metrics": metrics,
    }


def build_baseline(
    results: dict[str, Any],
    *,
    note: str = "",
    dataset_version: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """由若干变体的评测结果构造基线字典。

    Args:
        results: 变体名 → EvalResult。
        note: 备注。
        dataset_version: 覆盖数据集版本；None 时取首个结果的版本。
        generated_at: 覆盖生成时间。

    Returns:
        可 json.dump 的基线字典。
    """
    first = next(iter(results.values()), None)
    version = dataset_version or (first.golden.dataset_version if first is not None else "")
    return {
        "dataset_version": version,
        "note": note or "基线快照：用于 rag-eval evaluate --baseline 回归门禁",
        "generated_at": generated_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "variants": {variant: snapshot_result(result) for variant, result in results.items()},
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    """读取基线文件。

    Args:
        path: 基线 JSON 文件。

    Returns:
        基线字典。

    Raises:
        ValueError: 文件不存在、不是合法 JSON 或缺少 variants。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"基线文件不存在：{file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"基线文件不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("variants"), dict):
        raise ValueError("基线文件缺少 variants 对象")
    return payload


def compare_variant(
    current: dict[str, Any],
    baseline_variant: dict[str, Any],
    *,
    tolerance: float = 0.02,
) -> list[dict[str, Any]]:
    """比较单个变体的当前指标与基线指标。

    Args:
        current: snapshot_result 的结果。
        baseline_variant: 基线中该变体条目。
        tolerance: 允许的绝对变化（0.02 = 2 个百分点）。

    Returns:
        逐指标对比行，含 ok 与 note。
    """
    rows: list[dict[str, Any]] = []
    current_metrics = current.get("metrics", {})
    for metric, base_value in baseline_variant.get("metrics", {}).items():
        if base_value is None:
            continue
        cur_value = current_metrics.get(metric)
        if cur_value is None:
            rows.append(
                {
                    "metric": metric,
                    "baseline": base_value,
                    "current": None,
                    "diff": None,
                    "ok": False,
                    "note": "当前结果缺少该指标",
                    "lower_is_better": _is_lower_better(metric),
                }
            )
            continue
        diff = cur_value - base_value
        lower_is_better = _is_lower_better(metric)
        if lower_is_better:
            ok = cur_value <= base_value + tolerance
        else:
            ok = cur_value >= base_value - tolerance
        rows.append(
            {
                "metric": metric,
                "baseline": base_value,
                "current": cur_value,
                "diff": diff,
                "ok": ok,
                "note": "",
                "lower_is_better": lower_is_better,
            }
        )
    return rows


def compare_to_baseline(
    results: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tolerance: float = 0.02,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """比较本次评测与基线，返回全部对比行与违规列表。

    Args:
        results: 变体名 → EvalResult。
        baseline: load_baseline 的结果。
        tolerance: 允许的绝对变化。

    Returns:
        (all_rows, violations)；violations 为空表示门禁通过。
    """
    all_rows: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    first = next(iter(results.values()), None)
    current_version = first.golden.dataset_version if first is not None else ""
    base_version = str(baseline.get("dataset_version") or "")
    if base_version and current_version and base_version != current_version:
        violations.append(
            {
                "variant": "-",
                "metric": "dataset_version",
                "baseline": base_version,
                "current": current_version,
                "diff": None,
                "ok": False,
                "note": "数据集版本与基线不一致（升级数据集后请重建基线）",
                "lower_is_better": False,
            }
        )
    base_variants = baseline.get("variants", {})
    for variant, result in results.items():
        if variant not in base_variants:
            violations.append(
                {
                    "variant": variant,
                    "metric": "variant",
                    "baseline": None,
                    "current": variant,
                    "diff": None,
                    "ok": False,
                    "note": "基线中没有该变体",
                    "lower_is_better": False,
                }
            )
            continue
        for row in compare_variant(snapshot_result(result), base_variants[variant], tolerance=tolerance):
            row["variant"] = variant
            all_rows.append(row)
            if not row["ok"]:
                violations.append(row)
    return all_rows, violations
