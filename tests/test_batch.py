import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from openpyxl import load_workbook
import pandas as pd

from sabg import Analyzer, Config, load_run
from tests import FakeModel, sample_image


class BatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "input"
        self.root.mkdir()
        self.out = self.root.parent / "output"
        self.model = FakeModel()
        config = Config()
        config.output.save_excel = False
        self.analyzer = Analyzer(config, model=self.model)
        self.write_image("first.png")

    def write_image(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(cv2.imwrite(str(path), sample_image()))

    def run_folder(self, **kwargs):
        return self.analyzer.analyze_folder(self.root, output=self.out, progress=False, **kwargs)

    def test_recursive_reports_resume_and_failures(self):
        self.write_image("группа/чашка/first.png")
        broken = self.root / "bad.png"
        broken.write_bytes(b"corrupt")
        settings = self.analyzer.config.output
        settings.group_depth = 1
        settings.save_masks = settings.save_overlay = settings.save_excel = True
        settings.diagnostics = "full"
        run = self.run_folder(recursive=True)
        self.assertEqual(len(run.images), 2)
        self.assertEqual(len(run.errors), 1)
        self.assertEqual(len(run.cells), 4)
        self.assertEqual(set(run.groups.group_id), {".", "группа"})
        panels = (self.out / "diagnostics").rglob("*.png")
        self.assertEqual(sum(p.is_file() for p in panels), 10)
        self.assertTrue((self.out / "overlays/группа/чашка/first.png.png").is_file())
        self.assertTrue((self.out / "analysis.log").is_file())
        with np.load(self.out / "masks/first.png.npz") as masks:
            self.assertEqual(masks["analysis_1"].sum(), run.cells.area_px.iloc[0])
            self.assertEqual(masks["background_2"].dtype, bool)
        book = load_workbook(self.out / "results.xlsx", read_only=True)
        self.assertEqual(book.sheetnames, ["Summary", "Groups", "Images", "Cells", "Settings", "Errors"])
        self.assertEqual(book["Cells"].max_row, 5)
        book.close()

        self.write_image("bad.png")
        resumed = self.run_folder(recursive=True, resume=True)
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(len(resumed.cells), 6)
        self.assertTrue(resumed.errors.empty)
        pd.testing.assert_frame_equal(resumed.images, load_run(self.out).images)
        self.assertEqual(len(pd.read_csv(self.out / "tasks.csv")), 3)
        self.assertEqual(len((self.out / "results.jsonl").read_text().splitlines()), 3)
        self.assertEqual(resumed.config.output.directory, self.out)
        self.assertTrue(resumed.config.output.recursive)

    def test_resume_guards_inputs_settings_and_model(self):
        self.run_folder()
        original = (self.out / "results.jsonl").read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_folder()
        self.analyzer.config.segmentation.min_confidence = 0.99
        with self.assertRaises(ValueError):
            self.run_folder(resume=True)
        self.analyzer.config.segmentation.min_confidence = 0.7
        other = FakeModel()
        other.weights_sha256 = "synthetic-2"
        with self.assertRaises(ValueError):
            Analyzer(self.analyzer.config, model=other).analyze_folder(
                self.root, output=self.out, resume=True
            )
        other_root = self.root.parent / "other"
        other_root.mkdir()
        (other_root / "first.png").write_bytes((self.root / "first.png").read_bytes())
        with self.assertRaises(ValueError):
            self.analyzer.analyze_folder(other_root, output=self.out, resume=True)
        (self.root / "first.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_folder(resume=True)
        self.assertEqual((self.out / "results.jsonl").read_bytes(), original)
        self.assertEqual(self.model.calls, 1)

    def test_interruption_and_missing_artifact(self):
        self.analyzer.config.output.save_overlay = True
        self.run_folder()
        with (self.out / "results.jsonl").open("ab") as file:
            file.write(b'{"status": "incompl')
        self.run_folder(resume=True)
        self.assertEqual(self.model.calls, 1)
        (self.out / "overlays/first.png.png").unlink()
        self.run_folder(resume=True)
        self.assertEqual(self.model.calls, 2)
        self.assertTrue((self.out / "overlays/first.png.png").exists())

    def test_editing_saved_config_cannot_relabel_old_results(self):
        run = self.run_folder()
        run.config.metrics.positive_pixel_threshold = 0.30
        run.config.save(run.output / "config.yaml")
        self.analyzer.config = run.config
        with self.assertRaisesRegex(ValueError, "config.yaml"):
            self.run_folder(resume=True)
        self.assertEqual(self.model.calls, 1)

    def test_stop_on_error_and_read_partial_results(self):
        self.analyzer.config.output.continue_on_error = False
        (self.root / "second.png").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.run_folder()
        partial = load_run(self.out)
        self.assertEqual(len(partial.images), 1)
        self.assertEqual(len(partial.errors), 1)

    def test_no_background_and_empty_images(self):
        self.analyzer.config.background.minimum_pixel_count = 100000
        run = self.run_folder()
        self.assertEqual(run.summary["measured_cells"], 0)
        self.assertTrue(run.groups.mean_by_cell.isna().all())
        self.assertTrue(run.groups.mean_by_image.isna().all())
        self.assertEqual(run.summary["cells"], 2)

        config = Config()
        config.segmentation.min_confidence = 1
        config.output.save_csv = False
        result = Analyzer(config, model=FakeModel()).analyze_image(sample_image())
        single = result.save(self.out.parent / "one")
        self.assertEqual(single.summary["empty_images"], 1)
        self.assertTrue(single.cells.empty)
        self.assertFalse((single.output / "cells.csv").exists())
        self.assertTrue((single.output / "results.xlsx").is_file())

    def test_summary_separates_cell_and_image_means(self):
        self.write_image("other.png")
        previous = self.model.predict

        def predict(image):
            result = previous(image)
            if self.model.calls == 2:
                result["scores"][1] = 0
            return result

        self.model.predict = predict
        run = self.run_folder()
        self.assertEqual(len(run.cells), 3)
        group = run.groups.iloc[0]
        self.assertAlmostEqual(group.mean_by_image, run.images.mean_relative_dominance.mean())
        self.assertAlmostEqual(group.mean_by_cell, run.cells.relative_dominance.mean())
        self.assertAlmostEqual(group.mean_by_image, run.summary["mean_by_image"])
        self.assertAlmostEqual(group.mean_by_cell, run.summary["mean_by_cell"])
        self.assertNotEqual(group.mean_by_cell, group.mean_by_image)

    def test_does_not_analyze_own_outputs(self):
        self.out = self.root / "results"
        self.analyzer.config.output.save_overlay = True
        self.run_folder(recursive=True)
        self.run_folder(recursive=True, resume=True)
        self.assertEqual(self.model.calls, 1)
        record = json.loads((self.out / "results.jsonl").read_text())
        self.assertEqual(record["task"]["task_id"], "first.png")
