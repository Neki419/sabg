from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from sabg import Config, load_config
from sabg.config import BackgroundConfig, MetricsConfig


class ConfigTests(unittest.TestCase):
    def test_partial_yaml_and_round_trip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.yaml"
            path.write_text("segmentation:\n  min_confidence: 0.91\n", encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config.segmentation.min_confidence, 0.91)
            self.assertEqual(config.segmentation.erosion_radius_px, 3)
            self.assertEqual(config.metrics.positive_pixel_threshold, 0.05)
            config.save(path)
            self.assertEqual(config, load_config(path))
        self.assertEqual(load_config("sabg/default.yaml"), Config())

    def test_invalid_assignments_and_unknown_keys(self):
        config = Config()
        with self.assertRaises(ValidationError):
            config.segmentation.min_confidence = -1
        with self.assertRaises(ValidationError):
            Config(metrcis={})
        with self.assertRaises(ValidationError):
            BackgroundConfig(inner_radius_px=45)
        with self.assertRaises(ValidationError):
            MetricsConfig(value_minimum=0.8)
        with self.assertRaises(ValidationError):
            MetricsConfig(hue_max_deg=350, hue_transition_margin_deg=20)

    def test_independent_settings(self):
        initial = Config()
        copy = load_config(initial)
        copy.output.save_masks = True
        self.assertFalse(initial.output.save_masks)
        self.assertFalse(Config().output.save_masks)
