"""黄金集读取与校验单测。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_eval.dataset import DatasetError, load_golden, parse_golden, summarize_golden


def _payload(items: list[dict]) -> dict:
    return {"dataset_version": "t1", "note": "test", "corpus_fingerprint": {"chunk_count": 3}, "items": items}


class DatasetTest(unittest.TestCase):
    def test_valid_payload(self) -> None:
        golden = parse_golden(
            _payload(
                [
                    {"id": "q1", "question": "问题一", "relevant_chunk_ids": ["c1"], "category": "简单事实", "topic": "T"},
                    {"id": "q2", "question": "问题二", "relevant_chunk_ids": [], "answerable": False},
                ]
            )
        )
        self.assertEqual(len(golden.items), 2)
        self.assertTrue(golden.items[0].answerable)
        self.assertFalse(golden.items[1].answerable)
        self.assertEqual(golden.items[1].category, "未分类")
        summary = summarize_golden(golden)
        self.assertEqual(summary["answerable"], 1)
        self.assertEqual(summary["unanswerable"], 1)

    def test_answerable_inferred_from_relevant(self) -> None:
        golden = parse_golden(_payload([{"id": "q1", "question": "x", "relevant_chunk_ids": ["c1"]}]))
        self.assertTrue(golden.items[0].answerable)
        golden2 = parse_golden(_payload([{"id": "q1", "question": "x", "relevant_chunk_ids": []}]))
        self.assertFalse(golden2.items[0].answerable)

    def test_duplicate_id_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            parse_golden(
                _payload(
                    [
                        {"id": "q1", "question": "a", "relevant_chunk_ids": ["c1"]},
                        {"id": "q1", "question": "b", "relevant_chunk_ids": ["c2"]},
                    ]
                )
            )

    def test_answerable_without_relevant_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            parse_golden(_payload([{"id": "q1", "question": "a", "answerable": True, "relevant_chunk_ids": []}]))

    def test_unanswerable_with_relevant_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            parse_golden(_payload([{"id": "q1", "question": "a", "answerable": False, "relevant_chunk_ids": ["c1"]}]))

    def test_empty_question_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            parse_golden(_payload([{"id": "q1", "question": "  ", "relevant_chunk_ids": ["c1"]}]))

    def test_load_missing_file(self) -> None:
        with self.assertRaises(DatasetError):
            load_golden("not-exists-golden.json")

    def test_load_file_roundtrip(self) -> None:
        payload = _payload([{"id": "q1", "question": "问题", "relevant_chunk_ids": ["c1"]}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            golden = load_golden(path)
        self.assertEqual(golden.dataset_version, "t1")
        self.assertEqual(golden.items[0].relevant_chunk_ids, ("c1",))


if __name__ == "__main__":
    unittest.main()
