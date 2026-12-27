"""Окно SABG и последовательный запуск фоновых задач."""

from pathlib import Path
import sys
import traceback

from PySide6.QtCore import QEvent, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QLineEdit, QMainWindow, QMessageBox, QProgressBar,
    QStackedWidget, QVBoxLayout, QWidget,
)

from ..config import Config
from .common import STYLE, button, icon, label, row
from .report import Report
from .session import Engine, Session
from .settings import SettingsDock
from .workspace import Workspace


class Job(QThread):
    progress = Signal(int, int, str)

    def __init__(self, work, done, parent):
        super().__init__(parent)
        self.work = work
        self.done = done
        self.error = None
        self.value = None

    def run(self):
        try:
            self.value = self.work(self)
        except Exception as error:
            self.error = str(error) or type(error).__name__
            traceback.print_exc()


def gui_config():
    config = Config()
    config.output.directory = Path.home() / "SABG" / "results"
    config.output.recursive = True
    config.output.save_masks = True
    return config


class Window(QMainWindow):
    def __init__(self, config=None, engine=None):
        super().__init__()
        self.config = config or gui_config()
        self.engine = engine or Engine()
        self.session = None
        self.job = None
        self.closing = False
        self.stopped = False
        self.before_preview = None
        self.setWindowTitle("SABG · Анализ изображений")
        self.setWindowIcon(icon("logo", size=36))
        screen = self.screen().availableGeometry()
        self.resize(min(1320, screen.width()), min(835, screen.height() - 55))
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        root = QWidget()
        root.setObjectName("paper")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.folder = button("Открыть папку", "folder")
        self.open_saved = button("Открыть анализ", "history")
        self.settings = button("Параметры", "settings")
        self.summary = button("Сводка серии", "report")
        self.folder.clicked.connect(self.choose_folder)
        self.open_saved.clicked.connect(self.choose_run)
        self.settings.clicked.connect(self.show_settings)
        self.summary.clicked.connect(self.show_report)
        logo = label()
        logo.setPixmap(icon("logo", size=32).pixmap(32, 32))
        self.source = label("", "caption")
        self.source.setMaximumWidth(185)
        header = row(logo, label("SABG", "brand"), self.folder, self.open_saved,
                     self.source, None, self.settings, self.summary, margins=(15, 11, 15, 11), gap=10)
        header.setObjectName("header")
        layout.addWidget(header)
        self.pages = QStackedWidget()
        self.home = self.welcome()
        self.work = Workspace()
        self.work.files.currentRowChanged.connect(self.choose_image)
        self.work.decision.connect(self.toggle)
        self.report = Report()
        self.report.back.connect(self.show_work)
        self.report.inspect.connect(self.inspect)
        for page in (self.home, self.work, self.report):
            self.pages.addWidget(page)
        layout.addWidget(self.pages, 1)
        self.check = button("Проверить снимок", "check")
        self.batch = button("Обработать серию", "run", primary=True)
        self.stop = button("Остановить")
        self.check.clicked.connect(self.analyze_one)
        self.batch.clicked.connect(self.analyze_all)
        self.stop.clicked.connect(self.stop_batch)
        self.status = label("Откройте папку со снимками или сохранённый анализ", "caption")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setFixedSize(145, 7)
        self.progress.setTextVisible(False)
        bar = row(self.status, self.progress, self.stop, self.check, self.batch,
                  margins=(16, 10, 16, 10))
        bar.setObjectName("strip")
        layout.addWidget(bar)
        self.dock = SettingsDock(self)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.hide()
        self.dock.applied.connect(self.apply_settings)
        self.dock.preview.connect(self.preview_metrics)
        self.dock.visibilityChanged.connect(self.settings_visibility)
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.choose_folder)
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.show_settings)
        QApplication.instance().installEventFilter(self)
        self.controls()

    def welcome(self):
        page = QWidget()
        page.setObjectName("soft")
        layout = QVBoxLayout(page)
        layout.setSpacing(13)
        layout.addStretch()
        logo = label()
        logo.setPixmap(icon("logo", size=66).pixmap(66, 66))
        layout.addWidget(logo, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label("Анализ окрашивания клеток", "hero"), alignment=Qt.AlignmentFlag.AlignCenter)
        text = label("Перетащите папку сюда или выберите снимки на компьютере.", "caption")
        layout.addWidget(text, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addSpacing(8)
        start = button("Открыть папку", "folder", primary=True)
        start.clicked.connect(self.choose_folder)
        saved = button("Открыть анализ", "history")
        saved.clicked.connect(self.choose_run)
        layout.addWidget(row(None, start, saved, None))
        layout.addStretch()
        return page

    def controls(self):
        free = self.job is None
        editing = self.work.settings_open
        active = free and not editing
        session = self.session
        run = session.run if session else None
        inspecting = self.pages.currentWidget() == self.work
        reporting = self.pages.currentWidget() == self.report
        self.folder.setVisible(not editing)
        self.open_saved.setVisible(not editing)
        self.folder.setEnabled(active)
        self.open_saved.setEnabled(active)
        self.home.setEnabled(active)
        self.report.setEnabled(free)
        self.settings.setVisible(not reporting)
        self.settings.setEnabled(free and not reporting)
        self.summary.setVisible(inspecting and not editing)
        self.summary.setEnabled(bool(active and run))
        self.work.files.setEnabled(active)
        self.work.allow_decisions = active
        self.work.update_controls()
        self.check.setVisible(inspecting and active and self.work.result is None)
        self.batch.setVisible(bool(inspecting and active and session and len(session.paths) > len(session.done)))
        self.progress.setVisible(not free)
        self.stop.setVisible(not free and self.job.batch)
        self.setAcceptDrops(active)
        if session:
            count = len(session.paths)
            self.batch.setText(f"Продолжить · осталось {count - len(session.done)}"
                               if run else f"Обработать серию · {count}")
            self.batch.setEnabled(active and count > len(session.done) and
                                  (not run or run.metadata["kind"] == "folder"))
            self.check.setEnabled(active and self.work.result is None and not self.work.canvas.image.isNull())
            self.batch.setToolTip(str(session.output or session.config.output.directory))
            self.check.setToolTip("Сохранить измерения снимка как часть текущей серии")

    def start(self, text, work, done, *, batch=False):
        if self.job:
            return
        self.job = Job(work, done, self)
        self.job.batch = batch
        self.job.progress.connect(self.update_progress)
        self.job.finished.connect(self.finished)
        self.stop.setEnabled(True)
        self.progress.setRange(0, 0)
        self.status.setText(text)
        self.controls()
        self.job.start()

    def update_progress(self, index, total, name):
        self.progress.setRange(0, total)
        self.progress.setValue(index)
        prefix = f"{index+1} / {total}  ·  " if index < total else ""
        self.status.setText(prefix + name)

    def finished(self):
        job = self.job
        self.job = None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        self.controls()
        if job.error:
            self.status.setText("Ошибка · " + job.error[:120])
            if self.session and self.session.output:
                self.status.setToolTip(str(self.session.output))
            QMessageBox.warning(self, "SABG", job.error)
        else:
            job.done(job.value)
        self.controls()

    def stop_batch(self):
        if self.job:
            self.job.requestInterruption()
            self.stop.setEnabled(False)
            self.status.setText("Остановка после текущего снимка…")

    def choose_folder(self):
        if self.folder.isEnabled():
            path = QFileDialog.getExistingDirectory(self, "Папка со снимками")
            if path:
                self.open_folder(Path(path))

    def choose_run(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка с results.jsonl")
        if folder:
            self.open_run(Path(folder))

    def open_folder(self, root):
        self.start("Поиск изображений…", lambda _: Session(root, self.config, self.engine), self.use_session)

    def open_run(self, output):
        self.start("Открытие измерений…", lambda _: Session.open(output, self.engine), self.use_session)

    def use_session(self, session, current=0):
        self.session = session
        self.stopped = False
        self.config = session.config.model_copy(deep=True)
        self.source.setText(session.root.name)
        self.source.setToolTip(str(session.root))
        self.work.populate_files(session, current)
        self.work.style_view(self.config.visualization)
        self.show_work()
        if current < len(session.paths) and session.paths[current].is_file():
            self.choose_image(current)
        elif session.run:
            self.work.show_image(None)
            self.show_report()
            self.status.setText("Снимки недоступны. Открыты сохранённые таблицы.")

    def choose_image(self, index, selected=None):
        if self.job or index < 0:
            return
        path = self.session.paths[index]
        self.work.show_image(None)
        self.work.file_title.setText(path.name if len(path.name) <= 23 else path.name[:15] + "…" + path.suffix)
        self.work.file_title.setToolTip(str(path))

        def display(pair):
            image, result = pair
            self.work.show_image(image, result, self.session.review, selected)
            self.update_status()

        self.start("Открытие снимка…", lambda _: self.session.read(path), display)

    def update_status(self):
        session = self.session
        path = session.output or session.config.output.directory
        status = "Остановлено   ·   " if self.stopped else ""
        status += f"Обработано {len(session.done)} из {len(session.paths)}"
        if session.run and not session.run.errors.empty:
            status += f"   ·   Ошибок {len(session.run.errors)}"
        self.status.setText(f"{status}   ·   {path}")
        self.status.setToolTip(str(path))

    def analyze_one(self):
        self.stopped = False
        index = self.work.files.currentRow()
        path = self.session.paths[index]
        self.start("Подготовка модели и анализ снимка…", lambda _: self.session.check_image(path),
                   lambda result: self.display_result(result, index))

    def display_result(self, result, index, selected=None):
        self.work.populate_files(self.session, index)
        self.work.show_image(result.image, result, self.session.review, selected, keep_view=True)
        self.update_status()

    def analyze_all(self):
        path = self.session.paths[self.work.files.currentRow()]
        selected = self.work.current_id

        def process(job):
            self.session.process(job.progress.emit, job.isInterruptionRequested)
            return job.isInterruptionRequested()

        def completed(stopped):
            self.stopped = stopped
            paths = self.session.paths
            index = paths.index(path) if path in paths else 0
            if self.session.done and self.session.name(paths[index]) not in self.session.done:
                index = next(i for i, item in enumerate(paths) if self.session.name(item) in self.session.done)
                selected_id = None
            else:
                selected_id = selected
            self.work.populate_files(self.session, index)
            if not self.session.done and not self.session.run.errors.empty:
                self.update_status()
                self.show_report()
                self.report.tabs.setCurrentWidget(self.report.tables["Ошибки"])
            else:
                self.choose_image(index, selected_id)

        self.start("Подготовка серии и загрузка модели…", process, completed, batch=True)

    def toggle(self, cell_id, reason):
        if self.job or self.dock.isVisible():
            return
        try:
            self.session.review.toggle(self.work.result.image_id, cell_id, reason)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Не удалось сохранить решение", str(error))
            return
        self.work.refresh(cell_id)
        self.status.setText(f"Проверка сохранена   ·   Исключено в серии {len(self.session.review.excluded)}")

    def show_report(self):
        if self.pages.currentWidget() == self.report:
            self.show_work()
            return
        self.report.display(self.session.review)
        self.pages.setCurrentWidget(self.report)
        self.controls()

    def show_work(self):
        self.pages.setCurrentWidget(self.work)
        self.controls()

    def inspect(self, name, cell_id):
        for index, path in enumerate(self.session.paths):
            if self.session.name(path) == name:
                self.show_work()
                self.work.files.blockSignals(True)
                self.work.files.setCurrentRow(index)
                self.work.files.blockSignals(False)
                self.choose_image(index, cell_id or None)
                return

    def show_settings(self):
        if not self.settings.isEnabled():
            return
        if self.dock.isVisible():
            self.dock.hide()
            return
        self.dock.set_config(self.config)
        self.before_preview = self.work.result
        size = self.size()
        # Сначала освободить место для панели. Её ширина не зависит от длины путей в полях.
        self.settings_visibility(True)
        self.dock.show()
        self.resizeDocks([self.dock], [360], Qt.Orientation.Horizontal)
        self.resize(size)

    def settings_visibility(self, visible):
        if self.work.settings_open == visible:
            return
        self.work.settings_open = visible
        self.centralWidget().setMinimumWidth(600 if visible else 0)
        self.work.rail.setVisible(not (visible or self.work.compare.isChecked()))
        if not visible and self.before_preview is not None:
            base = self.before_preview
            self.before_preview = None
            self.work.show_metrics(base, preview=False)
            self.update_status()
        self.controls()

    def preview_metrics(self, candidate):
        base = self.before_preview
        if base is not None:
            result = base.recalculate(candidate.metrics)
            self.work.show_metrics(result, preview=True)
            self.status.setText("Предпросмотр порогов на исходных масках · Данные на диске не изменены")

    def apply_settings(self, config):
        old = self.config
        if not self.session:
            self.config = config
            self.dock.hide()
            return
        if config.model_copy(update={"visualization": old.visualization}) == old:
            self.dock.hide()
            self.config = config
            self.work.style_view(config.visualization)
            if not self.session.run:
                self.session.config = config.model_copy(deep=True)
            return
        if not self.session.paths or not self.session.root.is_dir():
            QMessageBox.warning(self, "Нет снимков", "Для нового запуска откройте папку с исходными снимками.")
            return
        previous = self.before_preview
        can_reuse = previous is not None and old.model == config.model and old.segmentation == config.segmentation
        if self.session.run:
            transfer = ("Для текущего снимка сохранятся маски и исключения. Другие снимки "
                        "нужно будет проверить заново." if can_reuse else
                        "В новом запуске нужно будет проверить клетки заново.")
            answer = QMessageBox.question(
                self, "Новый запуск",
                "Начать отдельный запуск с новыми параметрами? Прежние результаты и история "
                "останутся в своей папке.\n\n" + transfer,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        selected = self.work.current_id
        path = self.session.paths[self.work.files.currentRow()]
        prior = self.session.review
        self.dock.hide()

        def apply(_):
            session = Session(self.session.root, config, self.engine)
            index = session.paths.index(path) if path in session.paths else 0
            result = None
            if can_reuse and path in session.paths:
                result = session.check_image(path, previous)
                for name, n in sorted(prior.excluded):
                    if name == result.image_id:
                        session.review.toggle(name, n, "Перенос решения с тех же масок")
            return session, index, result

        def applied(data):
            session, index, result = data
            if result is None:
                self.use_session(session, index)
            else:
                self.session, self.config = session, config
                self.stopped = False
                self.work.style_view(config.visualization)
                self.display_result(result, index, selected)

        self.start("Применение настроек…", apply, applied)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.ApplicationDeactivate:
            self.work.canvas.peek = False
            self.work.canvas.update()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return False
        if event.key() == Qt.Key.Key_Space and kind == QEvent.Type.KeyRelease and self.work.canvas.peek:
            if not event.isAutoRepeat():
                self.work.canvas.peek = False
                self.work.canvas.update()
            return True
        if (self.job or self.pages.currentWidget() != self.work or self.dock.isVisible()
                or QApplication.activeModalWidget() or QApplication.activePopupWidget()
                or isinstance(QApplication.focusWidget(), QLineEdit) or not self.isActiveWindow()):
            return False
        if kind == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Space:
                self.work.canvas.peek = True
                self.work.canvas.update()
                return True
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                delta = 1 if event.key() == Qt.Key.Key_Right else -1
                index = self.work.files.currentRow() + delta
                if 0 <= index < self.work.files.count():
                    self.work.files.setCurrentRow(index)
                return True
        return False

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile() and Path(urls[0].toLocalFile()).is_dir():
            event.acceptProposedAction()

    def dropEvent(self, event):
        root = Path(event.mimeData().urls()[0].toLocalFile())
        if (root / "results.jsonl").is_file():
            self.open_run(root)
        else:
            self.open_folder(root)
        event.acceptProposedAction()

    def closeEvent(self, event):
        if self.job:
            self.closing = True
            self.stop_batch()
            event.ignore()
        else:
            QApplication.instance().removeEventFilter(self)
            event.accept()


def main(config: Config | None = None):
    app = QApplication(sys.argv)
    app.setApplicationName("SABG")
    app.setStyle("Fusion")
    window = Window(config)
    window.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        path = Path(sys.argv[1])
        opener = window.open_run if (path / "results.jsonl").is_file() else window.open_folder
        QTimer.singleShot(0, lambda: opener(path))
    return app.exec()
