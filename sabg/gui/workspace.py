"""Список снимков, просмотр, связанная таблица и проверка выбранной клетки."""

from functools import lru_cache

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QLineEdit, QListWidget,
    QListWidgetItem, QScrollArea, QSizePolicy, QSlider, QSplitter, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from .common import STATUSES, Table, button, label, number, row
from .viewer import Viewer

LAYERS = {
    "Контуры": "segmentation", "Фон клетки": "background", "Оригинал": "original",
    "Карта сигнала": "score_map", "Итоговый Drel": "dominance",
}


class Thumbnail(QStyledItemDelegate):
    @staticmethod
    @lru_cache(maxsize=64)
    def image(path):
        reader = QImageReader(path)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(260, 145, Qt.AspectRatioMode.KeepAspectRatio))
        return QPixmap.fromImage(reader.read())

    def paint(self, painter, option, index):
        path, count = index.data(Qt.ItemDataRole.UserRole)
        painter.save()
        selected = option.state & QStyle.StateFlag.State_Selected
        rect = option.rect.adjusted(6, 3, -6, -3)
        painter.setBrush(QColor("#ddf2ef" if selected else "#ffffff"))
        painter.setPen(QColor("#258780" if selected else "#dce6e9"))
        painter.drawRoundedRect(rect, 7, 7)
        frame = rect.adjusted(7, 6, -7, -27)
        pixmap = self.image(path)
        if not pixmap.isNull():
            size = pixmap.size().scaled(frame.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(frame.topLeft(), size)
            target.moveCenter(frame.center())
            painter.drawPixmap(target, pixmap)
        else:
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, "Нет превью")
        caption = rect.adjusted(8, rect.height()-26, -8, 0)
        painter.setPen(QColor("#113641"))
        if count is not None:
            painter.setPen(QColor("#006c68"))
            painter.drawText(caption, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"✓ {count}")
            caption.adjust(0, 0, -40, 0)
        text = option.fontMetrics.elidedText(index.data(), Qt.TextElideMode.ElideMiddle, caption.width())
        painter.drawText(caption, Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class Workspace(QWidget):
    decision = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.setObjectName("paper")
        self.current_id = None
        self.result = None
        self.settings_open = False
        self.allow_decisions = True
        self.preview = False
        self.files = QListWidget()
        self.files.setItemDelegate(Thumbnail(self.files))
        self.files.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.files.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.files.setUniformItemSizes(True)
        self.file_count = label("Снимки", "section")
        self.file_title = label("", "section")
        self.file_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.file_title.setMinimumWidth(40)
        self.canvas = Viewer()
        self.table = Table()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setMinimumHeight(98)
        self.layer = QComboBox()
        for title, layer in LAYERS.items():
            self.layer.addItem(title, layer)
        self.layer.setCurrentIndex(1)
        self.layer.currentIndexChanged.connect(self.change_layer)
        self.compare = button("Сравнить", "compare", tip="Синхронно показать оригинал и результат")
        self.compare.setCheckable(True)
        self.compare.toggled.connect(self.compare_views)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setFixedWidth(85)
        self.opacity.setToolTip("Непрозрачность заливки выбранной клетки и её фона")
        self.opacity.valueChanged.connect(self.set_opacity)
        fit = button("", "fit", tip="Вписать снимок в окно")
        fit.clicked.connect(self.canvas.fit)
        self.zoom = label("×1", "caption")
        self.zoom.setToolTip("Масштаб относительно вписанного снимка")
        self.canvas.scale_changed.connect(lambda z: self.zoom.setText(f"  ×{z:.3g}".replace(".", ",")))
        self.canvas.cell_clicked.connect(self.select)
        self.legend = label("", "caption")
        self.legend.setWordWrap(True)
        self.info = label("", "caption")
        self.info.setWordWrap(True)

        self.rail = QWidget()
        self.rail.setObjectName("rail")
        sidebar = QVBoxLayout(self.rail)
        sidebar.setContentsMargins(2, 8, 2, 2)
        sidebar.addWidget(row(self.file_count, None, margins=(10, 4, 10, 4)))
        sidebar.addWidget(self.files)
        self.rail.setMinimumWidth(140)
        self.rail.setMaximumWidth(360)

        main = QWidget()
        middle = QVBoxLayout(main)
        middle.setSpacing(0)
        middle.setContentsMargins(0, 0, 0, 0)
        middle.addWidget(row(self.file_title, self.layer, self.compare, margins=(12, 8, 10, 8)))
        self.vertical = QSplitter(Qt.Orientation.Vertical)
        self.vertical.setHandleWidth(3)
        view = QWidget()
        box = QVBoxLayout(view)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.canvas, 1)
        box.addWidget(row(self.legend, self.opacity, self.zoom, fit, margins=(10, 5, 10, 5)))
        self.vertical.addWidget(view)
        self.vertical.addWidget(self.table)
        self.vertical.setSizes([500, 177])
        self.vertical.setCollapsible(0, False)
        middle.addWidget(self.vertical)
        middle.addWidget(row(self.info, margins=(12, 6, 12, 6)))

        self.split = QSplitter()
        self.split.setHandleWidth(2)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.rail)
        self.split.addWidget(main)
        self.split.addWidget(self.inspector())
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([182, 720, 252])
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.split)
        self.show_image(None)

    def inspector(self):
        container = QScrollArea()
        container.setFrameShape(QScrollArea.Shape.NoFrame)
        container.setWidgetResizable(True)
        container.setMinimumWidth(239)
        content = QWidget()
        content.setObjectName("paper")
        container.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(13, 14, 13, 14)
        layout.setSpacing(14)
        self.prev = button("", "left", tip="Предыдущая клетка")
        self.next = button("", "right", tip="Следующая клетка")
        self.prev.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.cell_title = label("Клетка", "section")
        layout.addWidget(row(self.prev, None, self.cell_title, None, self.next))
        metric = QWidget()
        metric.setObjectName("metric")
        inner = QVBoxLayout(metric)
        inner.addWidget(label("Сигнал с учётом фона · Drel", "caption"))
        self.dominance = label("—", "value")
        inner.addWidget(self.dominance)
        layout.addWidget(metric)
        form = QFormLayout()
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.values = []
        for title in ("Сигнал клетки", "Сигнал фона", "Площадь, пикс.", "Пикселей с сигналом",
                      "Пикселей фона", "Покрытие фона", "Уверенность"):
            value = label("—")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            form.addRow(label(title, "caption"), value)
            self.values.append(value)
        layout.addLayout(form)
        self.focus_cell = button("К клетке", "zoom")
        self.focus_cell.clicked.connect(self.canvas.focus_cell)
        layout.addWidget(self.focus_cell)
        self.status = label("", "section")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.reason = QLineEdit()
        self.reason.setMaxLength(500)
        self.reason.setPlaceholderText("Причина (по желанию)")
        self.reason.setClearButtonEnabled(True)
        layout.addWidget(self.reason)
        self.toggle = button("Исключить из расчёта", "exclude")
        self.toggle.setToolTip("Решение сохраняется в истории. Повторное нажатие вернёт клетку.")
        self.toggle.clicked.connect(lambda: self.decision.emit(self.current_id, self.reason.text()))
        layout.addWidget(self.toggle)
        self.comment = label("", "caption")
        self.comment.setWordWrap(True)
        layout.addWidget(self.comment)
        layout.addStretch()
        shortcut = label("Пробел — оригинал\n←  →  — соседние снимки", "caption")
        layout.addWidget(shortcut)
        return container

    def populate_files(self, session, current=0):
        self.files.blockSignals(True)
        self.files.clear()
        Thumbnail.image.cache_clear()
        counts = {} if not session.run else session.run.images.set_index("image_id").cell_count.to_dict()
        for path in session.paths:
            name = session.name(path)
            item = QListWidgetItem(name)
            item.setSizeHint(QSize(110, 117))
            item.setToolTip(name)
            item.setData(Qt.ItemDataRole.UserRole, (str(path), counts.get(name)))
            self.files.addItem(item)
        self.file_count.setText(f"Снимки  ·  {len(session.paths)}")
        self.files.setCurrentRow(current)
        self.files.blockSignals(False)

    def compare_views(self, enabled):
        self.rail.setVisible(not (enabled or self.settings_open))
        self.canvas.compare = enabled
        if enabled and self.layer.currentData() == "original":
            self.layer.setCurrentIndex(1)
        self.canvas.update()

    def change_layer(self):
        mode = self.layer.currentData()
        if mode == "original":
            self.compare.setChecked(False)
        self.canvas.mode = mode
        self.opacity.setVisible(bool(self.result and mode in ("segmentation", "background")))
        legends = {
            "background": "Бирюзовый — клетки  ·  Жёлтый — клетка и фон",
            "segmentation": "Контуры клеток  ·  Пунктир — исключена",
            "original": "Оригинал без разметки",
            "score_map": "Сигнал пикселя  ·  0 — чёрный, 1 — жёлтый",
            "dominance": f"Drel от 0 до {number(self.canvas.maximum)}  ·  Серый — нет фона",
        }
        self.legend.setText(legends[mode] if self.result else "Исходное изображение")
        self.canvas.update()

    def set_opacity(self, value):
        self.canvas.alpha = value / 100
        self.opacity.setToolTip(f"Непрозрачность заливки {value}%")
        self.canvas.update()

    def style_view(self, config):
        self.canvas.draw_ids = config.draw_cell_ids
        self.canvas.show_confidence = config.draw_confidence
        self.canvas.show_dominance = config.draw_relative_dominance
        self.canvas.thickness = config.contour_thickness_px
        self.canvas.maximum = config.dominance_max
        self.canvas.layers.clear()
        self.opacity.setValue(round(config.overlay_alpha * 100))
        self.change_layer()

    def show_image(self, image, result=None, review=None, selected=None, *, keep_view=False):
        self.result = result
        self.review = review
        self.preview = False
        self.canvas.set_data(image, result, keep_view=keep_view)
        self.compare.setEnabled(result is not None)
        self.layer.setEnabled(result is not None)
        if result is None:
            self.compare.setChecked(False)
        self.table.setVisible(bool(result and result.cells))
        self.info.setText("Проверьте выбранный снимок" if image is not None else "")
        self.change_layer()
        self.refresh(selected)

    def show_metrics(self, result, *, preview):
        """При настройке порогов контуры и положение снимка остаются прежними."""
        self.preview = preview
        self.result = self.canvas.result = result
        self.canvas.layers.clear()
        self.refresh(self.current_id)

    def refresh(self, selected):
        if not self.result:
            self.select(None)
            return
        excluded = set()
        if self.review:
            excluded = {n for name, n in self.review.excluded if name == self.result.image_id}
        self.canvas.excluded = excluded
        frame = self.result.to_dataframe()
        frame.insert(1, "excluded", frame.cell_id.isin(excluded))
        keep = frame.loc[~frame.excluded, "relative_dominance"].dropna()
        mean = number(keep.mean()) if len(keep) else "—"
        self.info.setText(
            f"Найдено {len(frame)}    ·    Исключено {len(excluded)}    ·    Измерено {len(keep)}"
            f"    ·    Средний Drel {mean}"
        )
        self.table.display(frame[["cell_id", "relative_dominance", "area_px", "cell_dominance",
                                  "background_dominance", "excluded"]])
        self.table.selectionModel().currentRowChanged.connect(self.row_changed)
        if not len(frame):
            self.info.setText("Клеток после фильтрации нет")
            self.select(None)
            return
        if selected not in self.canvas.paths:
            selected = int(frame.loc[keep.idxmax(), "cell_id"]) if len(keep) else int(frame.cell_id.iloc[0])
        self.select(selected)

    def row_changed(self, current, previous):
        if current.isValid():
            self.select(int(self.table.model().dataframe.cell_id.iat[current.row()]))

    def step(self, direction):
        ids = list(self.canvas.paths)
        self.select(ids[(ids.index(self.current_id) + direction) % len(ids)])

    def update_controls(self):
        editable = self.allow_decisions and not self.preview and self.current_id is not None
        self.reason.setEnabled(editable)
        self.toggle.setEnabled(editable)

    def select(self, n):
        self.current_id = self.canvas.selected = n
        self.canvas.update()
        for item in (self.prev, self.next, self.focus_cell):
            item.setEnabled(n is not None)
        self.update_controls()
        self.reason.clear()
        self.comment.clear()
        if n is None:
            self.cell_title.setText("Клетка")
            self.dominance.setText("—")
            self.status.setText("Нет выбранной клетки")
            self.toggle.setText("Исключить из расчёта")
            for label_widget in self.values:
                label_widget.setText("—")
            return
        index = list(self.canvas.paths).index(n)
        if self.table.currentIndex().row() != index:
            self.table.selectRow(index)
        cell = self.result.get_cell(n)
        m = cell.metrics
        self.cell_title.setText(f"Клетка №{n}")
        self.dominance.setText(number(m.relative_dominance))
        values = (
            number(m.cell_dominance), number(m.background_dominance), str(cell.area),
            str(m.cell.positive_pixel_count), str(m.background.total_pixel_count) if m.background else "—",
            f"{cell.background_coverage_ratio:.1%}" if m.background else "—", f"{cell.confidence:.1%}",
        )
        for field, value in zip(self.values, values):
            field.setText(value)
        excluded = n in self.canvas.excluded
        status = "В расчёте" if m.background else STATUSES.get(cell.background_status, "Недостаточно фона")
        self.status.setText("Исключена вручную" if excluded else status)
        self.toggle.setText("Вернуть в расчёт" if excluded else "Исключить из расчёта")
        if self.review:
            for event in reversed(self.review.events):
                if event["image_id"] == self.result.image_id and event["cell_id"] == n:
                    self.comment.setText(event["reason"])
                    break
