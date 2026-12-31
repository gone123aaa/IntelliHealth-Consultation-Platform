"""指标函数单测（纯离线）。"""

from __future__ import annotations

import math
import unittest

from rag_eval.metrics import (
    first_relevant_rank,
    macro_mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class RecallTest(unittest.TestCase):
    def test_article_example(self) -> None:
        relevant = ["chunk_001", "chunk_002", "chunk_003", "chunk_004"]
        retrieved = ["chunk_002", "chunk_005", "chunk_001", "chunk_006", "chunk_003"]
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 5), 0.75)

    def test_small_k(self) -> None:
        relevant = ["a", "b", "c"]
        retrieved = ["x", "b", "y", "c"]
        self.assertEqual(recall_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 1 / 3)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 4), 2 / 3)

    def test_empty_inputs(self) -> None:
        self.assertEqual(recall_at_k([], ["a"], 5), 0.0)
        self.assertEqual(recall_at_k(["a"], [], 5), 0.0)
        self.assertEqual(recall_at_k(["a"], ["a"], 0), 0.0)

    def test_duplicates_count_once(self) -> None:
        self.assertAlmostEqual(recall_at_k(["a", "a", "b"], ["a", "b"], 2), 0.5)


class PrecisionTest(unittest.TestCase):
    def test_article_example(self) -> None:
        relevant = ["chunk_001", "chunk_002", "chunk_003", "chunk_004", "chunk_007"]
        retrieved = ["chunk_002", "chunk_005", "chunk_001", "chunk_006", "chunk_003"]
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 3 / 5)

    def test_denominator_is_k(self) -> None:
        self.assertAlmostEqual(precision_at_k(["a"], ["a"], 4), 0.25)


class RankTest(unittest.TestCase):
    def test_first_rank_and_rr(self) -> None:
        retrieved = ["x", "b", "c"]
        self.assertEqual(first_relevant_rank(retrieved, ["c"]), 3)
        self.assertEqual(first_relevant_rank(retrieved, ["z"]), None)
        self.assertAlmostEqual(reciprocal_rank(retrieved, ["c"]), 1 / 3)
        self.assertEqual(reciprocal_rank(retrieved, ["z"]), 0.0)

    def test_duplicate_keeps_position(self) -> None:
        self.assertAlmostEqual(reciprocal_rank(["x", "x", "a"], ["a"]), 1 / 3)


class NdcgTest(unittest.TestCase):
    def test_perfect(self) -> None:
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a", "b"], 5), 1.0)

    def test_second_position(self) -> None:
        expected = (1 / math.log2(3)) / 1.0
        self.assertAlmostEqual(ndcg_at_k(["x", "a"], ["a"], 5), expected)

    def test_ideal_uses_min_of_relevant_and_k(self) -> None:
        retrieved = ["a", "x"]
        expected = (1 / math.log2(2)) / (1 / math.log2(2) + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(retrieved, ["a", "b"], 2), expected)


class MeanTest(unittest.TestCase):
    def test_macro_mean_ignores_none(self) -> None:
        self.assertAlmostEqual(macro_mean([1.0, 0.8, None, 0.5]), (1 + 0.8 + 0.5) / 3)
        self.assertIsNone(macro_mean([None, None]))


if __name__ == "__main__":
    unittest.main()
