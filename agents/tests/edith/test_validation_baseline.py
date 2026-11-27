"""Regression policy tests for committed retrieval baselines."""

from __future__ import annotations

import unittest

from tests.edith.validation import check_performance_baseline, check_quality_baseline


class ValidationBaselineTests(unittest.TestCase):
    def test_quality_tolerance_applies_only_to_held_out_recall(self) -> None:
        baseline = {
            "retrieval": {
                "held_out_recall_at_3": 0.7,
                "held_out_recall_at_5": 0.75,
                "allowed_drop": 0.05,
            }
        }
        check_quality_baseline(
            {"held_out_recall_at_3": 0.65, "held_out_recall_at_5": 0.7}, baseline
        )
        with self.assertRaises(SystemExit):
            check_quality_baseline(
                {"held_out_recall_at_3": 0.64, "held_out_recall_at_5": 0.75}, baseline
            )

    def test_performance_threshold_allows_up_to_two_times_baseline(self) -> None:
        baseline = {"performance": {"warm_context_median_ms": 2.0, "max_regression_factor": 2.0}}
        check_performance_baseline({"warm_context_median_ms": 4.0}, baseline)
        with self.assertRaises(SystemExit):
            check_performance_baseline({"warm_context_median_ms": 4.01}, baseline)
