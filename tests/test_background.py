import unittest

from sabg import Config, filter_predictions, find_backgrounds
from tests import FakeModel, sample_image


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        predictions = FakeModel().predict(sample_image())
        self.cells = filter_predictions(predictions, self.config.segmentation)

    def test_excludes_neighbours(self):
        find_backgrounds(self.cells, self.config.background)
        for cell in self.cells:
            self.assertEqual(cell.background_status, "available")
            for other in self.cells:
                self.assertFalse((cell.background_mask & other.mask).any())

    def test_recomputing_removes_stale_background(self):
        settings = self.config.background
        find_backgrounds(self.cells, settings)
        settings.minimum_coverage_ratio = 1.0
        find_backgrounds(self.cells, settings)
        self.assertIsNone(self.cells[0].background_mask)
        self.assertEqual(self.cells[0].background_status, "insufficient_coverage")
        settings.minimum_pixel_count = 100000
        find_backgrounds(self.cells, settings)
        self.assertEqual(self.cells[0].background_status, "insufficient_pixels")
