from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
from openpyxl import load_workbook
import pandas as pd

from sabg import Analyzer, Config, Review, load_run
from tests import FakeModel, sample_image


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "снимки"
        self.root.mkdir()
        self.out = self.root.parent / "анализ"
        for name in ("a.png", "b.png"):
            self.assertTrue(cv2.imwrite(str(self.root / name), sample_image()))
        self.model = FakeModel()
        self.config = Config()
        self.config.output.save_masks = True

    def analyze(self, **kwargs):
        return Analyzer(self.config, model=self.model).analyze_folder(
            self.root, output=self.out, **kwargs
        )

    def test_decisions_are_local_persistent_and_reversible(self):
        run = self.analyze(progress=False)
        files = {path: path.read_bytes() for path in self.out.rglob("*") if path.is_file()}
        cells = run.cells.copy()
        review = Review(run)
        review.toggle("a.png", 2, "  На границе  ")
        self.assertEqual(review.current.summary["cells"], 3)
        self.assertEqual(review.current.summary["measured_cells"], 3)
        self.assertEqual(review.current.images.cell_count.tolist(), [1, 2])
        self.assertEqual(review.flagged.excluded.tolist(), [False, True, False, False])
        self.assertEqual(review.history.reason.tolist(), ["На границе"])
        group = review.current.groups.iloc[0]
        self.assertAlmostEqual(group.mean_by_cell, cells.loc[[0, 2, 3], "relative_dominance"].mean())
        self.assertAlmostEqual(group.mean_by_image, review.current.images.mean_relative_dominance.mean())
        self.assertNotEqual(group.mean_by_image, group.mean_by_cell)
        pd.testing.assert_frame_equal(run.cells, cells)
        self.assertEqual(run.summary["cells"], 4)

        reloaded = Review(load_run(self.out))
        self.assertEqual(reloaded.excluded, {("a.png", 2)})
        self.assertEqual(reloaded.current.summary, review.current.summary)
        reloaded.toggle("a.png", 2, "Перепроверено")
        restored = Review(load_run(self.out))
        self.assertFalse(restored.excluded)
        self.assertEqual(restored.history.excluded.tolist(), [True, False])
        self.assertEqual(restored.current.summary, run.summary)
        pd.testing.assert_frame_equal(restored.current.cells, cells)
        for path, data in files.items():
            self.assertEqual(path.read_bytes(), data, path.name)
        self.assertEqual(self.model.calls, 2)

    def test_missing_and_excluded_values_do_not_become_zero(self):
        self.config.background.minimum_pixel_count = 50000
        review = Review(self.analyze(progress=False))
        for name in ("a.png", "b.png"):
            for cell_id in (1, 2):
                review.toggle(name, cell_id)
                self.assertIsNone(review.current.summary["mean_by_cell"])
                self.assertIsNone(review.current.summary["mean_by_image"])
                self.assertTrue(review.current.groups.mean_by_cell.isna().all())
        self.assertEqual(review.current.summary["empty_images"], 2)
        self.assertEqual(review.current.summary["cells"], 0)
        self.assertEqual(review.original.summary["cells"], 4)

    def test_review_book_keeps_original_values_and_flags(self):
        review = Review(self.analyze(progress=False))
        review.toggle("a.png", 1, "=текст")
        for path in ["results.xlsx", "results.jsonl", "review.json"]:
            with self.assertRaises(ValueError):
                review.export(self.out / path)
        path = self.out / "reviewed.xlsx"
        review.export(path)
        book = load_workbook(path, read_only=True)
        self.addCleanup(book.close)
        self.assertEqual(book["Cells"].max_row, 5)
        self.assertEqual(book["Cells"]["AA1"].value, "excluded")
        self.assertTrue(book["Cells"]["AA2"].value)
        self.assertEqual(book["History"]["E2"].value, "=текст")
        self.assertEqual(book["History"]["E2"].data_type, "s")
        self.assertEqual(book["Summary"]["D2"].value, 3)
        self.assertEqual(book["Original"]["D2"].value, 4)

    def test_invalid_decision_and_failed_save_do_not_change_state(self):
        review = Review(self.analyze(progress=False))
        with self.assertRaises(ValueError):
            review.toggle("a.png", 999)
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                review.toggle("a.png", 1)
        self.assertFalse(review.excluded)
        self.assertTrue(review.history.empty)
        review.toggle("a.png", 1)
        run = load_run(self.out)
        run.cells.loc[0, "x_min"] += 1
        with self.assertRaisesRegex(ValueError, "Изменилась"):
            Review(run)

    def test_stop_then_resume_with_review_and_progress(self):
        calls = []
        partial = self.analyze(
            progress=lambda *args: calls.append(args), stop_requested=lambda: self.model.calls == 1
        )
        self.assertEqual(calls, [(0, 2, "a.png"), (1, 2, "Сохранение таблиц")])
        self.assertEqual(partial.summary["cells"], 2)
        self.assertTrue((self.out / "results.xlsx").exists())
        Review(partial).toggle("a.png", 1)
        finished = self.analyze(resume=True, progress=False)
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(Review(finished).current.summary["cells"], 3)

    def test_stop_before_retry_keeps_errors(self):
        (self.root / "a.png").write_bytes(b"corrupt")
        self.assertEqual(len(self.analyze(progress=False).errors), 1)
        resumed = self.analyze(progress=False, resume=True, stop_requested=lambda: True)
        self.assertEqual(resumed.errors.task_id.tolist(), ["a.png"])
        self.assertEqual(resumed.images.image_id.tolist(), ["b.png"])
