import unittest

from sabg import Config, filter_predictions
from tests import FakeModel, sample_image


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.config = Config().segmentation
        self.predictions = FakeModel().predict(sample_image())

    def test_masks_before_and_after_erosion(self):
        self.config.min_confidence = 0.91
        rejected = {}
        cells = filter_predictions(self.predictions, self.config, rejected=rejected)
        self.assertEqual([cell.id for cell in cells], [1])
        self.assertEqual(cells[0].mask.sum(), 40 ** 2)
        self.assertEqual(cells[0].area, 34 ** 2)
        self.assertEqual(rejected, {"low_confidence": 1})

    def test_border_and_disconnected_are_separate_reasons(self):
        self.predictions["masks"][0, 0, 0:20, 20:30] = 1
        self.predictions["masks"][1, 0, 2, 2] = 1
        self.config.remove_border_touching_masks = True
        rejected = {}
        self.assertFalse(filter_predictions(self.predictions, self.config, rejected=rejected))
        self.assertEqual(rejected, {"border_touching": 1, "disconnected_mask": 1})

    def test_threshold_equality_and_min_area(self):
        self.predictions["masks"] *= 0.5
        self.config.erosion_radius_px = 0
        self.config.min_area_px = 1800
        cells = filter_predictions(self.predictions, self.config)
        self.assertEqual([cell.area for cell in cells], [2250])
        self.assertEqual(cells[0].id, 1)
