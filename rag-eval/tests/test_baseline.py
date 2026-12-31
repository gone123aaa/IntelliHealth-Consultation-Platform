"""基线快照与回归门禁单测（纯离线）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rag_eval.baseline import (
    build_baseline,
    compare_to_baseline,
    compare_variant,
    load_baseline,
    snapshot_result,
)


def _result(
    *,
    version: str = "v1.2",
    recall10: float = 0.9,
    no_answer_hit: float = 0.1,
    errors: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        ks=(1, 10),
        golden=SimpleNamespace(dataset_version=version),
        overall={
            "count": 10,
            "unanswerable": 2,
            "errors": errors,
            "recall@1": 0.5,
            "recall@10": recall10,
            "mrr": 0.7,
            "ndcg@10": 0.8,
        },
        no_answer={"count": 2, "with_hits": 0, "hit_rate": no_answer_hit, "mean_hits": 0.1},
    )


class BaselineTest(unittest.TestCase):
    def test_snapshot_contains_expected_metrics(self) -> None:
        snap = snapshot_result(_result())
        self.assertEqual(snap["count"], 10)
        self.assertEqual(snap["ks"], [1, 10])
        self.assertAlmostEqual(snap["metrics"]["recall@10"], 0.9)
        self.assertAlmostEqual(snap["metrics"]["no_answer_hit_rate"], 0.1)
        self.assertEqual(snap["metrics"]["errors"], 0)
        self.assertNotIn("count", snap["metrics"])

    def test_compare_passes_within_tolerance(self) -> None:
        base = snapshot_result(_result(recall10=0.9))
        cur = snapshot_result(_result(recall10=0.89))  # 降 1pp，容差 2pp
        rows = compare_variant(cur, base, tolerance=0.02)
        self.assertTrue(all(row["ok"] for row in rows))

    def test_recall_drop_beyond_tolerance_fails(self) -> None:
        base = snapshot_result(_result(recall10=0.9))
        cur = snapshot_result(_result(recall10=0.85))  # 降 5pp
        rows = compare_variant(cur, base, tolerance=0.02)
        bad = [row for row in rows if not row["ok"]]
        self.assertEqual([row["metric"] for row in bad], ["recall@10"])

    def test_no_answer_increase_beyond_tolerance_fails(self) -> None:
        base = snapshot_result(_result(no_answer_hit=0.1))
        cur = snapshot_result(_result(no_answer_hit=0.4))
        rows = compare_variant(cur, base, tolerance=0.02)
        bad = [row for row in rows if not row["ok"]]
        self.assertEqual([row["metric"] for row in bad], ["no_answer_hit_rate"])

    def test_no_answer_decrease_passes(self) -> None:
        base = snapshot_result(_result(no_answer_hit=0.4))
        cur = snapshot_result(_result(no_answer_hit=0.1))
        rows = compare_variant(cur, base, tolerance=0.02)
        self.assertTrue(all(row["ok"] for row in rows))

    def test_dataset_version_mismatch_is_violation(self) -> None:
        baseline = build_baseline({"online": _result(version="v1.2")})
        _, violations = compare_to_baseline({"online": _result(version="v1.3")}, baseline)
        self.assertEqual([row["metric"] for row in violations], ["dataset_version"])

    def test_missing_variant_is_violation(self) -> None:
        baseline = build_baseline({"online": _result()})
        _, violations = compare_to_baseline({"bm25": _result()}, baseline)
        self.assertEqual([row["metric"] for row in violations], ["variant"])

    def test_build_and_load_roundtrip(self) -> None:
        baseline = build_baseline({"online": _result(), "bm25": _result(recall10=0.8)})
        self.assertEqual(baseline["dataset_version"], "v1.2")
        self.assertEqual(set(baseline["variants"]), {"online", "bm25"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
            loaded = load_baseline(path)
        self.assertEqual(loaded["dataset_version"], "v1.2")

    def test_load_missing_file_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_baseline("not-exists-baseline.json")


if __name__ == "__main__":
    unittest.main()
