"""Unit tests for the reusable S6E11 fusion utilities."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fraud_stack import (
    evaluate_gate,
    nested_weight_search,
    park_zero_risk,
    rank_blend,
    rank_correlation,
    rank_pct,
    roc_auc,
    sha256_file,
)


class TestRankPct(unittest.TestCase):
    def test_bounds_and_ordering(self):
        values = np.array([3.0, 1.0, 2.0, 4.0])
        ranked = rank_pct(values)
        self.assertTrue(np.all(ranked > 0.0))
        self.assertTrue(np.all(ranked < 1.0))
        self.assertTrue(np.all(np.diff(ranked[np.argsort(values)]) > 0))

    def test_handles_ties(self):
        values = np.array([1.0, 1.0, 2.0])
        ranked = rank_pct(values)
        self.assertAlmostEqual(ranked[0], ranked[1])
        self.assertLess(ranked[0], ranked[2])


class TestRankBlend(unittest.TestCase):
    def test_equal_weights(self):
        a = np.array([0.1, 0.2, 0.3, 0.4])
        b = np.array([0.4, 0.3, 0.2, 0.1])
        blended = rank_blend([a, b])
        expected = 0.5 * rank_pct(a) + 0.5 * rank_pct(b)
        np.testing.assert_allclose(blended, expected)

    def test_custom_weights_are_normalized(self):
        a = np.array([0.1, 0.2, 0.3, 0.4])
        b = np.array([0.4, 0.3, 0.2, 0.1])
        blended = rank_blend([a, b], weights=[2.0, 1.0])
        expected = (2.0 / 3.0) * rank_pct(a) + (1.0 / 3.0) * rank_pct(b)
        np.testing.assert_allclose(blended, expected)

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            rank_blend([np.arange(4), np.arange(5)])


class TestNestedWeightSearch(unittest.TestCase):
    def test_prefers_new_when_new_is_perfect(self):
        rng = np.random.default_rng(42)
        y = (rng.random(2000) < 0.2).astype(int)
        base = rng.normal(size=2000)
        new = y + rng.normal(scale=1e-3, size=2000)
        result = nested_weight_search(base, new, y, weights=np.linspace(0, 1, 21))
        self.assertLessEqual(result["best_weight_full"], 0.05)
        self.assertGreater(result["nested_auc"], 0.99)

    def test_prefers_base_when_new_is_noise(self):
        rng = np.random.default_rng(7)
        y = (rng.random(3000) < 0.2).astype(int)
        base = y + rng.normal(scale=1.0, size=3000)
        new = rng.normal(size=3000)
        result = nested_weight_search(base, new, y, weights=np.linspace(0, 1, 21))
        self.assertGreaterEqual(result["best_weight_full"], 0.95)
        self.assertAlmostEqual(result["nested_auc"], result["base_auc"], places=3)

    def test_reports_fold_weights(self):
        rng = np.random.default_rng(11)
        y = (rng.random(1000) < 0.2).astype(int)
        base = y + rng.normal(size=1000)
        new = y + rng.normal(size=1000)
        result = nested_weight_search(base, new, y, n_splits=4)
        self.assertEqual(len(result["fold_weights"]), 4)
        self.assertTrue(all(0.0 <= w <= 1.0 for w in result["fold_weights"]))


class TestGate(unittest.TestCase):
    def test_passes_when_all_conditions_hold(self):
        result = evaluate_gate(
            new_auc=0.960,
            base_auc=0.952,
            rank_corr=0.80,
            nested_auc=0.9525,
            min_new_auc=0.95,
            max_corr=0.995,
            min_gain=0.00002,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["reasons"], [])

    def test_fails_on_weak_new_model(self):
        result = evaluate_gate(
            new_auc=0.940,
            base_auc=0.952,
            rank_corr=0.80,
            nested_auc=0.952,
        )
        self.assertFalse(result["passed"])
        self.assertTrue(any("new AUC" in reason for reason in result["reasons"]))

    def test_fails_on_high_correlation(self):
        result = evaluate_gate(
            new_auc=0.960,
            base_auc=0.952,
            rank_corr=0.9999,
            nested_auc=0.953,
        )
        self.assertFalse(result["passed"])
        self.assertTrue(any("rank correlation" in reason for reason in result["reasons"]))

    def test_fails_without_gain(self):
        result = evaluate_gate(
            new_auc=0.960,
            base_auc=0.952,
            rank_corr=0.80,
            nested_auc=0.95201,
        )
        self.assertFalse(result["passed"])
        self.assertTrue(any("nested gain" in reason for reason in result["reasons"]))


class TestParking(unittest.TestCase):
    def test_masked_rows_go_below_active_rows(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        mask = np.array([False, False, True, False, True])
        parked = park_zero_risk(scores, mask)
        self.assertLess(parked[mask].max(), parked[~mask].min())

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            park_zero_risk(np.arange(4), np.array([True, False]))


class TestMetrics(unittest.TestCase):
    def test_rank_correlation(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(rank_correlation(a, b), 1.0)

    def test_roc_auc_matches_perfect_ranking(self):
        y = np.array([0, 0, 1, 1])
        score = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(roc_auc(y, score), 1.0)


class TestIO(unittest.TestCase):
    def test_sha256_file_matches_hashlib(self):
        payload = b"submission-audit" * 1000
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            path.write_bytes(payload)
            self.assertEqual(
                sha256_file(path),
                hashlib.sha256(payload).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
