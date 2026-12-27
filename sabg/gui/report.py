"""Сводка серии, переход к исходным снимкам и экспорт проверки."""

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QMessageBox, QTabWidget, QVBoxLayout, QWidget,
)

from .common import Table, button, label, number, row


class Report(QWidget):
    inspect = Signal(str, int)
    back = Signal()

    def __init__(self):
        super().__init__()
        self.review = None
        self.setObjectName("paper")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        close = button("К снимку", "left")
        close.clicked.connect(self.back)
        self.original = QCheckBox("До ручной проверки")
        self.original.toggled.connect(self.populate)
        self.folder = button("Результаты", "folder")
        self.folder.clicked.connect(self.show_folder)
        layout.addWidget(row(close, label("Сводка серии", "title"), None, self.original, self.folder))
        self.stats = []
        cards = []
        for heading in ("Учтено клеток", "С измерением", "Средний Drel по снимкам", "Средний Drel по клеткам"):
            value = label("", "value")
            self.stats.append(value)
            card = QWidget()
            card.setObjectName("metric")
            box = QVBoxLayout(card)
            box.addWidget(label(heading, "caption"))
            box.addWidget(value)
            cards.append(card)
        layout.addWidget(row(*cards))
        self.info = label("", "caption")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.tabs = QTabWidget()
        self.tables = {}
        for name in ("Группы", "Снимки", "Клетки", "История", "Ошибки"):
            table = Table()
            self.tables[name] = table
            self.tabs.addTab(table, name)
            table.doubleClicked.connect(self.open_row)
        self.charts = []
        for name in ("Распределение", "Сравнение групп"):
            page = QWidget()
            QVBoxLayout(page)
            self.charts.append(page)
            self.tabs.addTab(page, name)
        self.canvas = None
        self.tabs.currentChanged.connect(self.tab_changed)
        layout.addWidget(self.tabs)
        self.hint = label("", "caption")
        self.hint.setWordWrap(True)
        self.save = button("Таблица CSV", "export")
        self.save.clicked.connect(self.save_current)
        excel = button("Проверка в Excel", "export", primary=True,
                       tip="Сохранить итог после проверки, исходные значения и историю")
        excel.clicked.connect(self.export_excel)
        layout.addWidget(row(self.hint, self.save, excel))

    def show_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.review.original.output)))

    def display(self, review):
        self.review = review
        self.original.blockSignals(True)
        self.original.setChecked(False)
        self.original.blockSignals(False)
        self.original.setEnabled(bool(review.events))
        self.populate()

    def populate(self):
        run = self.review.original if self.original.isChecked() else self.review.current
        summary = run.summary
        for widget, key in zip(self.stats, ("cells", "measured_cells", "mean_by_image", "mean_by_cell")):
            widget.setText(number(summary[key]))
        mode = "До проверки" if self.original.isChecked() else f"Исключено вручную {len(self.review.excluded)}"
        self.info.setText(
            f"Снимков обработано {summary['images']}   ·   Без клеток {summary['empty_images']}"
            f"   ·   Ошибок {summary['failed']}   ·   {mode}   ·   {run.output.name}"
        )
        self.tables["Группы"].display(run.groups)
        self.tables["Снимки"].display(run.images)
        first = ["image_id", "cell_id", "relative_dominance", "area_px", "cell_dominance", "background_dominance"]
        self.tables["Клетки"].display(run.cells[first + [c for c in run.cells if c not in first]])
        self.tables["История"].display(self.review.history)
        self.tables["Ошибки"].display(run.errors[["task_id", "error"]])
        self.tab_changed()

    def open_row(self, index):
        record = index.model().dataframe.iloc[index.row()]
        if "image_id" in record:
            self.inspect.emit(record.image_id, int(record.get("cell_id", 0)))
        elif "group_id" in record:
            table = self.tables["Снимки"]
            self.tabs.setCurrentWidget(table)
            matches = table.model().dataframe.group_id == record.group_id
            if matches.any():
                table.selectRow(int(matches.idxmax()))
        elif "task_id" in record:
            self.inspect.emit(record.task_id, 0)

    def tab_changed(self):
        page = self.tabs.currentWidget()
        chart = page in self.charts
        self.save.setText("Сохранить PNG" if chart else "Таблица CSV")
        if not chart:
            self.hint.setText("Двойной щелчок открывает снимок. CSV сохраняет выделенные строки или всю таблицу.")
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        if self.canvas is None:
            self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
        page.layout().addWidget(self.canvas)
        self.canvas.show()
        figure = self.canvas.figure
        figure.clear()
        axis = figure.subplots()
        run = self.review.original if self.original.isChecked() else self.review.current
        if not run.summary["measured_cells"]:
            axis.text(0.5, 0.5, "Нет измерений с доступным фоном", ha="center")
            axis.set_axis_off()
            self.hint.setText("Неопределённые значения исключены.")
        elif page is self.charts[0]:
            values = run.cells.relative_dominance.dropna()
            axis.hist(values, bins=min(30, max(5, int(len(values)**0.5))), color="#137b75", rwidth=0.93)
            axis.set(xlabel="Сигнал с учётом фона (Drel)", ylabel="Число клеток")
            self.hint.setText("Каждая клетка с измеренным сигналом входит в распределение один раз.")
        else:
            groups = run.images.dropna(subset=["mean_relative_dominance"]).groupby("group_id")
            samples = [group.mean_relative_dominance.values for _, group in groups]
            names = ["Основная папка" if name == "." else name for name, _ in groups]
            axis.boxplot(samples, patch_artist=True, boxprops={"facecolor": "#a7e3da"},
                         medianprops={"color": "#005e5c", "linewidth": 2})
            axis.set_xticks(range(1, len(names)+1), names, rotation=25, ha="right")
            axis.set_ylabel("Средний Drel снимка")
            self.hint.setText("Каждое наблюдение здесь — среднее по одному снимку с измерениями.")
        axis.grid(axis="y", alpha=0.2)
        self.canvas.draw_idle()

    def save_current(self):
        page = self.tabs.currentWidget()
        chart = page in self.charts
        extension = "png" if chart else "csv"
        name = self.tabs.tabText(self.tabs.currentIndex())
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить", str(self.review.original.output / f"{name}.{extension}"),
            f"{extension.upper()} (*.{extension})",
        )
        if not path:
            return
        try:
            target = Path(path).resolve()
            if target.suffix.lower() != "." + extension:
                target = Path(f"{target}.{extension}")
            if chart:
                self.canvas.figure.savefig(target, dpi=180)
            else:
                if target.parent == self.review.original.output and target.name.lower() in (
                    "images.csv", "groups.csv", "tasks.csv", "cells.csv"
                ):
                    raise ValueError("Выберите отдельное имя для экспорта")
                data = page.model().dataframe
                indices = sorted(index.row() for index in page.selectionModel().selectedRows())
                if indices:
                    data = data.iloc[indices]
                data.to_csv(target, index=False, encoding="utf-8-sig")
            self.hint.setText(f"Сохранено в {target}")
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Ошибка экспорта", str(error))

    def export_excel(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результаты проверки", str(self.review.original.output / "reviewed.xlsx"),
            "Excel (*.xlsx)",
        )
        if path:
            try:
                if not Path(path).suffix:
                    path += ".xlsx"
                self.review.export(Path(path))
                self.hint.setText(f"Книга проверки сохранена в {path}")
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "Ошибка экспорта", str(error))
