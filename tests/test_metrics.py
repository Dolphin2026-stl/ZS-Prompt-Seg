"""Unit tests for binary region and boundary metrics."""

from __future__ import annotations

import unittest

import numpy as np

from src.metrics import boundary_f_score, boundary_iou, mask_iou


class SegmentationMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.mask = rng.random((64, 64)) > 0.75

    def test_identical_masks_score_one(self) -> None:
        self.assertEqual(mask_iou(self.mask, self.mask.copy()), 1.0)
        self.assertEqual(boundary_iou(self.mask, self.mask.copy(), 5), 1.0)
        scores = boundary_f_score(self.mask, self.mask.copy(), 5)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["fscore"], 1.0)

    def test_non_overlapping_masks_score_zero(self) -> None:
        rng = np.random.default_rng(7)
        size = int(rng.integers(8, 13))
        first = np.zeros((64, 64), dtype=bool)
        second = np.zeros_like(first)
        first[4 : 4 + size, 4 : 4 + size] = True
        second[-4 - size : -4, -4 - size : -4] = True
        self.assertEqual(mask_iou(first, second), 0.0)
        self.assertEqual(boundary_iou(first, second, 5), 0.0)
        self.assertEqual(boundary_f_score(first, second, 5)["fscore"], 0.0)

    def test_empty_mask_policy(self) -> None:
        empty = np.zeros((16, 16), dtype=bool)
        nonempty = empty.copy()
        nonempty[4:8, 4:8] = True
        self.assertEqual(mask_iou(empty, empty), 1.0)
        self.assertEqual(boundary_iou(empty, empty, 5), 1.0)
        self.assertEqual(boundary_f_score(empty, empty, 5)["fscore"], 1.0)
        self.assertEqual(mask_iou(empty, nonempty), 0.0)
        self.assertEqual(boundary_iou(empty, nonempty, 5), 0.0)
        self.assertEqual(boundary_f_score(empty, nonempty, 5)["fscore"], 0.0)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            mask_iou(np.zeros((4, 4)), np.zeros((5, 5)))


if __name__ == "__main__":
    unittest.main()
