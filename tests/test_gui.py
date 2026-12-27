"""Интеграционные проверки окна без дисплея, скачивания весов и диалогов."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import pandas as pd

from sabg import Analyzer, Config, load_config
from sabg.gui.session import Engine, Session
from tests import FakeModel, write_sample_image

HAS_QT = find_spec("PySide6") is not None
if HAS_QT:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from sabg.gui.app import Window, gui_config


class SampleFolder(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "снимки"
        self.root.mkdir()
        self.out = self.root.parent / "отчёты"
        self.model = FakeModel()
        self.engine = Engine(lambda cfg: Analyzer(cfg, model=self.model))
        for name in ("a.tif", "b.tif"):
            write_sample_image(self.root / name)


class SessionTests(SampleFolder):
    def setUp(self):
        super().setUp()
        self.config = Config()
        self.config.output.directory = self.out
        self.config.output.save_excel = False
        self.config.output.save_masks = True

    def test_check_then_open_then_process_without_repeated_inference(self):
        session = Session(self.root, self.config, self.engine)
        path = self.root / "b.tif"
        alternate_path = self.root / ".." / self.root.name / path.name
        before = session.check_image(alternate_path)
        session.review.toggle("b.tif", 2)
        session = Session.open(session.output, self.engine)
        self.assertEqual(len(session.paths), 2)
        loaded = session.check_image(alternate_path)
        pd.testing.assert_frame_equal(before.to_dataframe(), loaded.to_dataframe())
        self.assertEqual(self.model.calls, 1)
        self.assertEqual(session.review.excluded, {("b.tif", 2)})
        write_sample_image(self.root / "c.tif")
        session.process(False, lambda: False)
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(len(session.paths), 3)
        self.assertEqual(len(session.review.current.cells), 5)
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "изменён"):
            session.read(path)

    def test_read_empty_or_missing_background_without_model(self):
        for mode in ("empty", "no_background"):
            config = self.config.model_copy(deep=True)
            if mode == "empty":
                config.segmentation.min_confidence = 1
            else:
                config.background.minimum_pixel_count = 50000
            session = Session(self.root, config, self.engine)
            original = session.check_image(session.paths[0])
            saved = Session.open(session.output, Engine(lambda _: self.fail("Модель вызвана повторно")))
            _, loaded = saved.read(saved.paths[0])
            pd.testing.assert_frame_equal(original.to_dataframe(), loaded.to_dataframe())
            self.assertIsNone(saved.review.current.summary["mean_by_cell"])

    def test_manual_check_after_interrupted_write(self):
        session = Session(self.root, self.config, self.engine)
        session.check_image(session.paths[0])
        session.review.toggle("a.tif", 2)
        journal = session.output / "results.jsonl"
        with journal.open("ab") as file:
            file.write(b'{"task": ')
        saved = Session.open(session.output, self.engine)
        saved.check_image(saved.paths[1])
        self.assertEqual(len(journal.read_bytes().splitlines()), 2)
        self.assertEqual(len(saved.review.current.cells), 3)
        self.assertEqual(self.model.calls, 2)

    def test_read_saved_single_image_with_custom_id(self):
        path = self.root / "b.tif"
        result = self.engine.get(self.config).analyze_image(path, image_id="клетки")
        result.save(self.out)
        loaded = Session.open(self.out, self.engine)
        self.assertEqual(loaded.paths, [path])
        _, new = loaded.read(path)
        self.assertEqual(new.image_id, result.image_id)
        self.assertEqual(self.model.calls, 1)

    def test_reuse_masks_only_with_matching_segmentation(self):
        source = Session(self.root, self.config, self.engine)
        path = source.paths[0]
        before = source.check_image(path)
        self.config.background.minimum_pixel_count = 50000
        other = Session(self.root, self.config, self.engine)
        after = other.check_image(path, before)
        self.assertIsNone(after.get_cell(1).metrics.relative_dominance)
        self.assertIsNotNone(before.get_cell(1).metrics.relative_dominance)
        self.assertEqual(self.model.calls, 1)
        self.config.segmentation.min_area_px = 9999
        with self.assertRaisesRegex(ValueError, "новые маски"):
            Session(self.root, self.config, self.engine).check_image(path, before)


@unittest.skipUnless(HAS_QT, 'Для проверки окна установите пакет с опцией [gui]')
class WindowTests(SampleFolder):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")

    def setUp(self):
        super().setUp()
        config = gui_config()
        config.output.directory = self.out
        self.warning = self.enterContext(patch.object(QMessageBox, "warning"))
        self.enterContext(patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes))
        self.exceptions = self.enterContext(patch.object(sys, "excepthook"))
        self.window = Window(config, self.engine)
        self.addCleanup(self.close_window)
        self.window.resize(1152, 730)
        self.window.show()
        self.window.activateWindow()
        self.window.open_folder(self.root)
        self.wait()
        self.work = self.window.work
        self.assertEqual(self.work.files.count(), 2)

    def close_window(self):
        self.window.close()
        self.wait()
        self.window.deleteLater()
        self.app.processEvents()
        self.warning.assert_not_called()
        self.exceptions.assert_not_called()

    def wait(self):
        limit = time.monotonic() + 30
        while self.window.job is not None:
            self.app.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), limit)
        self.app.processEvents()

    def check_image(self):
        self.window.check.click()
        self.wait()
        self.assertEqual(self.work.result.cell_count, 2)

    def test_canvas_table_comparison_navigation_and_original(self):
        self.check_image()
        canvas = self.work.canvas
        self.work.table.selectRow(1)
        self.assertEqual(canvas.selected, 2)
        self.work.compare.click()
        self.app.processEvents()
        self.assertEqual(len(canvas.panes()), 2)
        point = QPointF(27, 30)
        for pane in canvas.panes():
            pos = canvas.transform(pane).map(point)
            self.assertLess((canvas.image_point(pos) - point).manhattanLength(), 1e-6)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos.toPoint())
        self.assertEqual(self.work.current_id, 1)
        self.assertEqual(self.work.table.currentIndex().row(), 0)
        self.assertEqual(self.work.cell_title.text(), "Клетка №1")
        self.work.focus_cell.click()
        self.assertGreater(canvas.zoom, 1)
        self.assertEqual(*(canvas.transform(pane).m11() for pane in canvas.panes()))
        canvas.fit()
        for i in range(self.work.layer.count()):
            self.work.layer.setCurrentIndex(i)
            self.assertFalse(canvas.grab().isNull())
        canvas.setFocus()
        QTest.keyPress(canvas, Qt.Key.Key_Space)
        self.assertTrue(canvas.peek)
        QTest.keyRelease(canvas, Qt.Key.Key_Space)
        self.assertFalse(canvas.peek)
        QTest.keyClick(canvas, Qt.Key.Key_Right)
        self.wait()
        self.assertEqual(self.work.files.currentRow(), 1)
        self.assertIsNone(self.work.result)
        QTest.keyClick(canvas, Qt.Key.Key_Left)
        self.wait()
        self.assertEqual(self.work.result.image_id, "a.tif")
        self.assertEqual(self.model.calls, 1)

    def test_review_report_charts_and_return_to_cell(self):
        self.check_image()
        self.work.select(1)
        self.work.reason.setText("Две клетки")
        self.work.toggle.click()
        self.assertEqual(self.work.canvas.excluded, {1})
        self.assertEqual(self.work.comment.text(), "Две клетки")
        self.window.batch.click()
        self.wait()
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(len(self.window.session.review.current.cells), 3)
        self.window.open_run(self.window.session.output)
        self.wait()
        self.window.summary.click()
        report = self.window.report
        self.assertEqual(report.stats[0].text(), "3")
        report.original.click()
        self.assertEqual(report.stats[0].text(), "4")
        report.original.click()
        for i in (5, 6):
            report.tabs.setCurrentIndex(i)
            self.app.processEvents()
            self.assertTrue(report.canvas.figure.axes)
        chart = self.out / "группы.png"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(chart), "")):
            report.save.click()
        self.assertGreater(chart.stat().st_size, 500)
        table = report.tables["Клетки"]
        report.tabs.setCurrentWidget(table)
        table.selectRow(0)
        csv = self.out / "выбор.csv"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(csv), "")):
            report.save.click()
        self.assertEqual(pd.read_csv(csv).cell_id.tolist(), [2])
        history = report.tables["История"]
        report.open_row(history.model().index(0, 0))
        self.wait()
        self.assertEqual(self.work.current_id, 1)
        self.assertEqual(self.work.canvas.excluded, {1})
        self.work.toggle.click()
        self.assertEqual(self.window.session.review.current.summary["cells"], 4)
        self.assertEqual(self.model.calls, 2)

    def test_preview_cancel_apply_and_yaml_profile(self):
        self.check_image()
        self.work.select(2)
        self.work.toggle.click()
        old_run = self.window.session.output
        before = self.work.result
        contours = self.work.canvas.paths
        self.window.resize(1024, 710)
        self.app.processEvents()
        width = self.window.width()
        self.window.settings.click()
        self.app.processEvents()
        self.assertEqual(self.window.width(), max(width, self.window.minimumSizeHint().width()))
        dock = self.window.dock
        self.assertEqual(dock.config(), self.window.config)
        dock.sections.setCurrentIndex(2)
        dock.fields["metrics", "positive_pixel_threshold"].setValue(0.75)
        QTest.qWait(450)
        self.assertEqual(self.work.result.config.metrics.positive_pixel_threshold, 0.75)
        self.assertIs(contours, self.work.canvas.paths)
        self.assertFalse(self.work.toggle.isEnabled())
        self.assertEqual(self.window.session.output, old_run)
        dock.hide()
        self.assertIs(self.work.result, before)
        self.window.settings.click()
        dock.fields["metrics", "positive_pixel_threshold"].setValue(0.5)
        profile = self.out / "профиль.yaml"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(profile), "")):
            dock.save_profile()
        self.assertEqual(load_config(profile), dock.config())
        dock.set_config(Config())
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(profile), "")):
            dock.open_profile()
        self.assertEqual(dock.config().metrics.positive_pixel_threshold, 0.5)
        dock.apply()
        self.wait()
        self.assertNotEqual(self.window.session.output, old_run)
        self.assertEqual(self.window.session.review.excluded, {("a.tif", 2)})
        self.assertEqual(self.work.result.config.metrics.positive_pixel_threshold, 0.5)
        self.assertEqual(self.model.calls, 1)
        self.assertEqual(Session.open(old_run, self.engine).config.metrics, before.config.metrics)

    def test_invalid_yaml_and_inconsistent_settings_do_not_change_run(self):
        self.check_image()
        original = self.window.session
        self.window.settings.click()
        dock = self.window.dock
        profile = self.out / "ошибка.yaml"
        profile.write_text("metrics: [", encoding="utf-8")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(profile), "")):
            dock.open_profile()
        self.warning.assert_called_once()
        self.warning.reset_mock()
        dock.fields["background", "outer_radius_px"].setValue(1)
        dock.apply()
        self.assertTrue(dock.message.text())
        self.assertTrue(dock.isVisible())
        self.assertIs(self.window.session, original)
        dock.hide()
        self.assertTrue(self.work.toggle.isEnabled())

    def test_stop_and_continue_from_window(self):
        self.window.batch.click()
        self.window.stop.click()
        self.wait()
        self.assertTrue(self.window.stopped)
        self.assertTrue(self.window.batch.isEnabled())
        self.window.batch.click()
        self.wait()
        self.assertFalse(self.window.stopped)
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(len(self.window.session.done), 2)
