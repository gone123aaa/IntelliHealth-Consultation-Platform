"""执行器、报告与通用适配器单测（合成数据，不依赖真实 RAG）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_eval.adapters.base import AdapterError, RetrieverAdapter, coerce_hits
from rag_eval.adapters.jsonl import JsonlAdapter
from rag_eval.dataset import parse_golden
from rag_eval.models import GoldenItem, Hit
from rag_eval.report import render_markdown, write_outputs
from rag_eval.runner import run_evaluation


class FakeAdapter(RetrieverAdapter):
    name = "fake"
    variants = ("default", "empty")

    def __init__(self, table: dict[str, list[str]]) -> None:
        self._table = table
        self.calls: list[tuple[str, int, str]] = []

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "default") -> list[Hit]:
        self.calls.append((item.id, top_k, variant))
        if item.id == "boom":
            raise AdapterError("simulated failure")
        if variant == "empty":
            return []
        ids = self._table.get(item.id, [])
        return [Hit(chunk_id=cid, rank=i, score=0.9 - i * 0.1) for i, cid in enumerate(ids[:top_k], 1)]


def _golden():
    return parse_golden(
        {
            "dataset_version": "v-test",
            "items": [
                {"id": "q1", "question": "题1", "relevant_chunk_ids": ["a", "b"], "category": "简单事实", "topic": "T1"},
                {"id": "q2", "question": "题2", "relevant_chunk_ids": ["c"], "category": "多条件", "topic": "T1"},
                {"id": "q3", "question": "题3", "relevant_chunk_ids": [], "answerable": False, "category": "无答案", "topic": "T2"},
                {"id": "boom", "question": "题4", "relevant_chunk_ids": ["d"], "category": "简单事实", "topic": "T2"},
            ],
        }
    )


class RunnerTest(unittest.TestCase):
    def test_metrics_and_aggregates(self) -> None:
        adapter = FakeAdapter(
            {
                "q1": ["a", "x", "b"],       # recall@1=0.5, @3=1.0; rr=1.0
                "q2": ["x", "c", "y", "c"],  # recall@1=0, @3=1.0; rr=0.5
                "q3": ["z"],                 # 无答案题有命中
            }
        )
        result = run_evaluation(_golden(), adapter, "default", ks=(1, 3), top_k=3)
        self.assertEqual(result.variant, "default")
        self.assertEqual(result.top_k, 3)
        rows = {row.item.id: row for row in result.results}
        self.assertAlmostEqual(rows["q1"].metrics["recall@1"], 0.5)
        self.assertAlmostEqual(rows["q1"].metrics["recall@3"], 1.0)
        self.assertEqual(rows["q1"].missing_ids, [])
        self.assertEqual(rows["q2"].ranks, {"c": 2})
        self.assertAlmostEqual(rows["q2"].metrics["mrr"], 0.5)
        self.assertIn("boom", rows)
        self.assertIsNotNone(rows["boom"].error)
        self.assertEqual(rows["boom"].metrics["recall@3"], 0.0)
        self.assertEqual(rows["q3"].metrics["hit_count"], 1.0)

        overall = result.overall
        # 可答题是 q1/q2/boom 三题：recall@3 = (1 + 1 + 0) / 3
        self.assertAlmostEqual(overall["recall@3"], 2 / 3)
        self.assertAlmostEqual(overall["recall@1"], (0.5 + 0 + 0) / 3)
        self.assertEqual(overall["errors"], 1)
        self.assertAlmostEqual(overall["micro_recall@3"], 3 / 4)
        self.assertIn("简单事实", result.by_category)
        self.assertEqual(result.by_category["简单事实"]["count"], 2)
        self.assertEqual(result.by_category["多条件"]["count"], 1)
        self.assertEqual(result.no_answer["count"], 1)
        self.assertEqual(result.no_answer["with_hits"], 1)
        self.assertAlmostEqual(result.no_answer["hit_rate"], 1.0)

    def test_top_k_truncation_and_variant_passthrough(self) -> None:
        adapter = FakeAdapter({"q1": ["a", "b"], "boom": []})
        result = run_evaluation(_golden(), adapter, "empty", ks=(1,), top_k=2)
        self.assertTrue(all(call[2] == "empty" for call in adapter.calls))
        self.assertTrue(all(call[1] == 2 for call in adapter.calls))
        self.assertTrue(all(row.hits == [] for row in result.results))

    def test_report_outputs(self) -> None:
        adapter = FakeAdapter({"q1": ["a", "x", "b"], "q2": ["x", "y", "z"], "q3": ["z"]})
        result = run_evaluation(_golden(), adapter, "default", ks=(1, 3), top_k=3)
        markdown = render_markdown(result, max_failures=10)
        self.assertIn("# RAG 召回率评测报告", markdown)
        self.assertIn("Recall@3", markdown)
        self.assertIn("无答案题", markdown)
        self.assertIn("q2", markdown)
        self.assertIn("boom", markdown)

        with tempfile.TemporaryDirectory() as tmp:
            paths = write_outputs(result, tmp)
            self.assertTrue(paths["report_md"].is_file())
            detail = json.loads(paths["detail_json"].read_text(encoding="utf-8"))
            self.assertEqual(detail["variant"], "default")
            self.assertEqual(len(detail["questions"]), 4)
            raw = json.loads(paths["raw_hits_json"].read_text(encoding="utf-8"))
            q1 = next(row for row in raw if row["id"] == "q1")
            self.assertEqual([hit["chunk_id"] for hit in q1["hits"]], ["a", "x", "b"])


class CoerceAndJsonlTest(unittest.TestCase):
    def test_coerce_aliases_and_wrapper(self) -> None:
        hits = coerce_hits(
            {"results": [{"id": "c1", "similarity": 0.8, "content": "正文", "file": "a.pdf", "page_no": 2}]},
            top_k=5,
        )
        self.assertEqual(hits[0].chunk_id, "c1")
        self.assertAlmostEqual(hits[0].score, 0.8)
        self.assertEqual(hits[0].text, "正文")
        self.assertEqual(hits[0].source, "a.pdf")
        self.assertEqual(hits[0].page, 2)
        self.assertEqual(hits[0].rank, 1)

    def test_coerce_missing_id_raises(self) -> None:
        with self.assertRaises(AdapterError):
            coerce_hits([{"score": 0.5}])

    def test_jsonl_adapter(self) -> None:
        records = [
            {"id": "q1", "hits": [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.4}]},
            {"question": "题2", "hits": [{"chunk_id": "c"}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hits.jsonl"
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
            adapter = JsonlAdapter(path)
            hits = adapter.retrieve(GoldenItem(id="q1", question="随便"), 1)
            self.assertEqual([hit.chunk_id for hit in hits], ["a"])
            hits2 = adapter.retrieve(GoldenItem(id="unknown", question="题2"), 5)
            self.assertEqual([hit.chunk_id for hit in hits2], ["c"])
            with self.assertRaises(AdapterError):
                adapter.retrieve(GoldenItem(id="q9", question="没有"), 5)

    def test_json_array_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hits.json"
            path.write_text(json.dumps([{"id": "q1", "hits": [{"chunk_id": "a"}]}]), encoding="utf-8")
            adapter = JsonlAdapter(path)
            self.assertEqual(adapter.retrieve(GoldenItem(id="q1", question="x"), 3)[0].chunk_id, "a")


if __name__ == "__main__":
    unittest.main()
