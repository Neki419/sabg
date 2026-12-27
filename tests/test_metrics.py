import unittest

import numpy as np

from sabg import (
    Config,
    calculate_region_metrics,
    calculate_relative_dominance,
    calculate_score_map,
)


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.settings = Config().metrics

    def test_rgb_colors_and_hue_boundaries(self):
        image = np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 0, 0]]], dtype=np.uint8)
        self.settings.hue_transition_margin_deg = 0
        scores = calculate_score_map(image, self.settings)
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_array_equal(scores, [[1, 1, 0, 0]])

    def test_dominance_and_threshold(self):
        self.settings.positive_pixel_threshold = 0.25
        scores = np.array([[0, 0.1, 0.25, 0.75]], dtype=np.float32)
        region = calculate_region_metrics(scores, np.ones_like(scores, bool), self.settings)
        self.assertEqual(region.positive_pixel_count, 2)
        self.assertEqual(region.positive_area_fraction, 0.5)
        self.assertEqual(region.mean_positive_score, 0.5)
        self.assertEqual(region.dominance, 0.25)
        self.assertAlmostEqual(
            calculate_relative_dominance(region.dominance, 0.1, self.settings),
            0.15 / 0.900001,
        )
        self.assertEqual(calculate_relative_dominance(0.1, 0.3, self.settings), 0)
        self.assertEqual(calculate_relative_dominance(1, 1, self.settings), 0)

    def test_invalid_mask(self):
        scores = np.zeros((2, 2))
        for mask in (np.ones_like(scores), np.ones((3, 3), bool), np.zeros_like(scores, bool)):
            with self.assertRaises(ValueError):
                calculate_region_metrics(scores, mask, self.settings)
