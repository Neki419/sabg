import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from sabg import Analyzer, Config, load_image
from tests import FakeModel, sample_image


class AnalyzerTests(unittest.TestCase):
    def test_matches_original_pipeline(self):
        # Эталон получен в исходном sabg на тех же пикселях и предсказаниях.
        reference = json.loads(Path(__file__).with_name("reference.json").read_text())
        result = Analyzer(model=FakeModel()).analyze_image(sample_image(), image_id="reference")
        rows = result.to_dataframe().to_dict("records")
        self.assertEqual(len(rows), len(reference["rows"]))
        for row, expected in zip(rows, reference["rows"], strict=True):
            self.assertEqual(row.keys(), expected.keys())
            for key, value in expected.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(row[key], value, places=6, msg=key)
                else:
                    self.assertEqual(row[key], value)
        for cell, expected in zip(result.cells, reference["masks"], strict=True):
            masks = cell.mask, cell.analysis_mask, cell.background_mask
            self.assertEqual([hashlib.sha256(a.tobytes()).hexdigest() for a in masks], expected)

    def test_recalculate_is_independent_and_reuses_masks(self):
        model = FakeModel()
        original = Analyzer(model=model).analyze_image(sample_image())
        previous = original.get_cell(1).metrics
        settings = Config().metrics
        settings.positive_pixel_threshold = 1.0
        other = original.recalculate(settings)
        self.assertEqual(model.calls, 1)
        self.assertIs(original.get_cell(1).metrics, previous)
        self.assertIs(original.cells[0].mask, other.cells[0].mask)
        self.assertNotEqual(previous, other.get_cell(1).metrics)
        self.assertEqual(original.config.metrics.positive_pixel_threshold, 0.05)
        self.assertEqual(other.config.metrics.positive_pixel_threshold, 1.0)
        with self.assertRaises(KeyError):
            original.get_cell(0)

    def test_no_background_is_not_zero(self):
        config = Config()
        config.background.minimum_pixel_count = 100000
        result = Analyzer(config, model=FakeModel()).analyze_image(sample_image())
        self.assertEqual(result.cell_count, 2)
        self.assertEqual(result.summary["measured_cell_count"], 0)
        self.assertIsNone(result.summary["mean_relative_dominance"])
        self.assertTrue(result.to_dataframe().relative_dominance.isna().all())
        self.assertIsNotNone(result.cells[0].metrics.cell_dominance)
        self.assertIsNone(result.cells[0].metrics.background_dominance)

    def test_changing_weight_name_cannot_relabel_loaded_model(self):
        analyzer = Analyzer(model=FakeModel())
        analyzer.config.model.weights = "other.pth"
        with self.assertRaisesRegex(ValueError, "Analyzer"):
            analyzer.analyze_image(sample_image())
        self.assertEqual(analyzer.model.calls, 0)

    def test_empty_detection_and_invalid_input(self):
        config = Config()
        config.segmentation.min_confidence = 1.0
        result = Analyzer(config, model=FakeModel()).analyze_image(sample_image())
        self.assertEqual(result.to_dataframe().shape, (0, 26))
        self.assertEqual(result.rejected, {"low_confidence": 2})
        self.assertIsNone(result.summary["mean_relative_dominance"])
        self.assertEqual(result.render().ndim, 3)
        for array in [np.zeros((4, 4), np.uint8), np.zeros((8, 8, 3), float)]:
            with self.assertRaises(ValueError):
                load_image(array)

    def test_render_uses_original_coordinates_without_inference(self):
        model = FakeModel()
        image = sample_image()
        result = Analyzer(model=model).analyze_image(image)
        for view in ["segmentation", "background", "score_map", "dominance"]:
            panel = result.render(view, draw_relative_dominance=True, dominance_max=0.01)
            self.assertEqual(panel.shape, image.shape)
            self.assertEqual(panel.dtype, np.uint8)
        np.testing.assert_array_equal(result.render("original"), sample_image())
        self.assertEqual(model.calls, 1)
        self.assertEqual(result.config.visualization.dominance_max, 1)
        with self.assertRaises(ValueError):
            result.render("unknown")
