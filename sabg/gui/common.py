"""Общие элементы интерфейса и русские подписи показателей."""

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QHBoxLayout, QLabel, QPushButton, QTableView, QWidget,
)

TEAL = "#006c68"
ICONS = {
    "logo": "M3 13Q3 4 13 3Q22 2 21 9Q21 14 15 16Q12 21 7 21Q2 20 3 13ZM9 10a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M19 19a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0",
    "folder": "M3 19V5H9L11 7H21V10M2 19L5 10H22L19 19Z",
    "history": "M3 12A9 9 0 1 1 6 19M3 6V12H9M12 7V12L16 14",
    "settings": "M3 6H8M12 6H21M3 12H14M18 12H21M3 18H6M10 18H21M8 4V8H12V4ZM14 10V14H18V10ZM6 16V20H10V16Z",
    "report": "M3 3H21V21H3ZM3 9H21M3 15H21M10 9V21",
    "compare": "M3 4H21V20H3ZM12 4V20M15 8L18 11M15 12L18 15",
    "fit": "M4 10V4H10M14 4H20V10M20 14V20H14M10 20H4V14",
    "zoom": "M18 10A7 7 0 1 1 4 10A7 7 0 0 1 18 10ZM16 15L22 21M8 10H14M11 7V13",
    "left": "M15 5L8 12L15 19",
    "right": "M9 5L16 12L9 19",
    "run": "M6 4L20 12L6 20Z",
    "check": "M3 11L9 17L21 5",
    "exclude": "M21 12A9 9 0 1 1 3 12A9 9 0 0 1 21 12M8 12H16",
    "export": "M12 3V15M7 10L12 15L17 10M4 15V20H20V15",
}


def icon(name, color=TEAL, size=18):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path '
           f'd="{ICONS[name]}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
           'stroke-linejoin="round" fill="none"/></svg>')
    image = QPixmap(size * 2, size * 2)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    image.setDevicePixelRatio(2)
    return QIcon(image)


def button(text, symbol=None, *, primary=False, tip=None):
    item = QPushButton(text)
    if primary:
        item.setProperty("primary", True)
    if symbol:
        item.setIcon(icon(symbol, "white" if primary else TEAL))
    if tip:
        item.setToolTip(tip)
        item.setAccessibleName(tip)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    return item


def label(text="", name=""):
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setObjectName(name)
    return item


def row(*items, margins=(0, 0, 0, 0), gap=8):
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            stretch = isinstance(item, QLabel) and item.wordWrap()
            layout.addWidget(item, int(stretch))
    return widget


def number(value):
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, float):
        if 1e-8 <= abs(value) < 1e-4:
            return f"{value:.11f}".rstrip("0").replace(".", ",")
        return f"{value:.5g}".replace(".", ",")
    return str(value)


NAMES = {
    "image_id": "Снимок", "cell_id": "Клетка", "group_id": "Группа",
    "cell_count": "Клеток", "measured_cell_count": "С результатом",
    "image_count": "Снимков", "measured_image_count": "С измерениями",
    "mean_by_image": "По снимкам", "mean_by_cell": "По клеткам",
    "mean_relative_dominance": "Средний Drel", "relative_dominance": "Drel",
    "area_px": "Площадь, пикс.", "cell_dominance": "Сигнал клетки",
    "background_dominance": "Сигнал фона", "confidence": "Уверенность",
    "background_status": "Фон", "status": "Статус", "excluded": "Исключена",
    "time_utc": "Время UTC", "reason": "Причина", "task_id": "Снимок",
    "error": "Ошибка", "rejected_count": "Отсеяно", "rejected_by_reason": "Причины отсева",
    "background_coverage_ratio": "Покрытие фона", "absolute_excess": "Превышение",
    "width_px": "Ширина", "height_px": "Высота", "class_label": "Класс",
    "x_min": "X мин.", "y_min": "Y мин.", "x_max": "X макс.", "y_max": "Y макс.",
    "analysis_status": "Статус анализа", "background_pixel_count": "Пикселей фона",
    "background_candidate_pixel_count": "Пикселей в кольце",
    "cell_total_pixel_count": "Пикселей в клетке", "background_total_pixel_count": "Пикселей в фоне",
    "cell_positive_pixel_count": "С сигналом в клетке", "background_positive_pixel_count": "С сигналом в фоне",
    "cell_positive_area_fraction": "Доля сигнала в клетке", "background_positive_area_fraction": "Доля сигнала в фоне",
    "cell_mean_positive_score": "Средний сигнал активных пикселей клетки",
    "background_mean_positive_score": "Средний сигнал активных пикселей фона",
}

STATUSES = {
    "available": "Есть", "insufficient_pixels": "Мало пикселей",
    "insufficient_coverage": "Низкое покрытие", "empty_cell_mask": "Пустая маска",
    "complete": "Измерена", "background_unavailable": "Нет фона",
    "minimum_area": "Малая площадь", "low_confidence": "Низкая уверенность",
    "border_touching": "На краю", "disconnected_mask": "Разрыв маски",
    "empty_after_erosion": "Нет пикселей после удаления края",
}


class FrameModel(QAbstractTableModel):
    """Показывать только видимые строки DataFrame, в том числе для больших серий."""

    def __init__(self, data, parent):
        super().__init__(parent)
        self.dataframe = data.reset_index(drop=True)
        self.numeric = [dtype.kind in "ifb" for dtype in data.dtypes]

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.dataframe)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.dataframe.columns)

    def headerData(self, section, orientation, role):
        if orientation == Qt.Orientation.Horizontal:
            column = self.dataframe.columns[section]
            if role == Qt.ItemDataRole.DisplayRole:
                return NAMES.get(column, column)
            if role == Qt.ItemDataRole.ToolTipRole:
                return column

    def data(self, index, role):
        if not index.isValid():
            return None
        col = self.dataframe.columns[index.column()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self.dataframe.iat[index.row(), index.column()]
            if col == "excluded":
                return "Да" if value else "Нет"
            if col in ("background_status", "analysis_status"):
                return STATUSES.get(value, value)
            if col == "rejected_by_reason":
                return ", ".join(f"{STATUSES.get(k, k)} ({v})" for k, v in value.items()) or "—"
            if col == "group_id" and value == ".":
                return "Основная папка"
            return str(value) if role == Qt.ItemDataRole.ToolTipRole else number(value)
        if role == Qt.ItemDataRole.ForegroundRole:
            if "excluded" in self.dataframe and self.dataframe["excluded"].iat[index.row()]:
                return QColor("#a34426")
        if role == Qt.ItemDataRole.TextAlignmentRole and self.numeric[index.column()]:
            return Qt.AlignmentFlag.AlignCenter


class Table(QTableView):
    def __init__(self):
        super().__init__()
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setShowGrid(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(29)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setMinimumSectionSize(70)
        self.setWordWrap(False)

    def display(self, frame):
        old = self.model()
        selection = self.selectionModel()
        self.setModel(FrameModel(frame, self))
        if old is not None:
            old.deleteLater()
            selection.deleteLater()
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for i, key in enumerate(frame.columns):
            width = self.fontMetrics().horizontalAdvance(NAMES.get(key, key)) + 27
            self.setColumnWidth(i, max(width, 230 if key in ("image_id", "group_id", "time_utc", "task_id") else 90))


STYLE = """
QWidget { color: #172f40; font-size: 13px; }
QMainWindow, QDialog, QWidget#paper, QDockWidget, QScrollArea { background: white; }
QLabel { background: transparent; }
QLabel#brand { font-size: 19px; font-weight: 700; }
QLabel#title { font-size: 20px; font-weight: 600; }
QLabel#hero { font-size: 28px; font-weight: 600; }
QLabel#caption { font-size: 12px; color: #51697a; }
QLabel#section { font-size: 14px; font-weight: 600; }
QLabel#value { color: #006c68; font-size: 24px; font-weight: 600; }
QLabel#alert { color: #a53d23; }
QWidget#metric { background: #e2f5f2; border-radius: 9px; }
QWidget#header { background: white; border-bottom: 1px solid #d5e0e5; }
QWidget#strip { background: #f3f7f8; border-top: 1px solid #d5e0e5; }
QWidget#rail, QWidget#soft { background: #f3f7f8; }
QPushButton, QToolButton, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
  border: 1px solid #cedce1; border-radius: 6px; background: white;
  padding: 6px 10px; min-height: 18px; selection-background-color: #00756e;
}
QPushButton:!enabled, QToolButton:!enabled {color:#8b9ba3; background: #f2f5f6; border-color:#e4ebee;}
QPushButton:hover, QToolButton:hover { background:#eef7f7; border-color: #70a9a7; }
QPushButton:checked { background:#e2f5f2; color:#005c56; border-color:#258782; font-weight:600; }
QPushButton[primary=true]:enabled {background:#006c68; color:white; border-color:#006c68; font-weight:600;}
QPushButton[primary=true]:enabled:hover { background:#005651; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {border-color:#00867f;}
QCheckBox {spacing:7px;}
QCheckBox::indicator {width:15px; height:15px;}
QListWidget, QTableView, QComboBox QAbstractItemView {background:white; border:0; selection-background-color:#ddf3ef; selection-color:#00544f;}
QListWidget {background:transparent;outline:0;}
QListWidget::item {border-radius:6px; padding:6px; border:1px solid transparent;}
QListWidget::item:selected {background:#ddf3ef;border:1px solid #298881;color:#00544f;}
QListWidget::item:hover:!selected {background:white;}
QHeaderView::section {text-align:left;background:#f1f5f7; color:#465f70; padding:6px; font-size:12px; border:0; border-bottom:1px solid #d6e0e5;}
QTableView::item {border-bottom:1px solid #edf1f3;padding:3px 6px;}
QTableView::item:selected {background:#ddf3ef;color:#00544f;}
QSplitter::handle {background:#dce5e8;}
QSplitter::handle:hover {background:#63a6a2;}
QTabWidget::pane {border:1px solid #dce5e8; background:white;}
QTabBar::tab {padding:9px 14px;color:#51697a; background:white; border-bottom:2px solid transparent;}
QTabBar::tab:selected {border-bottom-color:#00776f;color:#005f59;font-weight:600;}
QSlider::groove:horizontal {height:4px;background:#d3dfe4;border-radius:2px;}
QSlider::sub-page:horizontal {background:#00837b;border-radius:2px;}
QSlider::handle:horizontal {background:#007970;width:14px; margin:-5px 0; border-radius:7px;}
QProgressBar {background:#e2e9ec; border:0; border-radius:3px;}
QProgressBar::chunk {background:#007970;border-radius:3px;}
QToolTip {color:white; background:#173341; padding:4px; border:0;}
"""
