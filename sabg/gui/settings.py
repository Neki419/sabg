"""Редактор полного профиля. Изменения проверяются до применения."""

from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QLineEdit,
    QMessageBox, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)
from yaml import YAMLError

from ..config import Config, load_config
from .common import button, label, row


# Параметры сгруппированы по смыслу. Пределы и проверку диапазонов задаёт Config.
SECTIONS = {
    "segmentation": ("Сегментация", {
        "min_confidence": "Мин. уверенность",
        "mask_probability_threshold": "Порог маски",
        "erosion_radius_px": "Удалить край, пикс.",
        "min_area_px": "Мин. площадь, пикс.",
        "remove_disconnected_masks": "Исключать разрывы",
        "component_connectivity": "Связность",
        "remove_border_touching_masks": "Исключать на краю",
    }),
    "background": ("Локальный фон", {
        "inner_radius_px": "Ближний радиус, пикс.",
        "outer_radius_px": "Дальний радиус, пикс.",
        "cell_exclusion_buffer_px": "Отступ, пикс.",
        "minimum_pixel_count": "Мин. число пикселей",
        "minimum_coverage_ratio": "Мин. покрытие",
    }),
    "metrics": ("Расчёт сигнала", {
        "positive_pixel_threshold": "Порог пикселя",
        "hue_min_deg": "Мин. оттенок, °",
        "hue_max_deg": "Макс. оттенок, °",
        "hue_transition_margin_deg": "Переход, °",
        "saturation_minimum": "Мин. насыщенность",
        "saturation_full_score": "Полная насыщенность",
        "value_minimum": "Мин. яркость",
        "value_full_score": "Полная яркость",
        "normalization_epsilon": "Постоянная ε",
    }),
    "visualization": ("Отображение", {
        "draw_cell_ids": "Номера клеток",
        "draw_confidence": "Уверенность",
        "draw_relative_dominance": "Показывать Drel",
        "dominance_max": "Максимум шкалы Drel",
        "overlay_alpha": "Непрозрачность",
        "contour_thickness_px": "Толщина контура",
        "font_scale": "Размер подписей",
        "font_thickness_px": "Толщина шрифта",
        "maximum_panel_side_px": "Сторона панели, пикс.",
        "title_height_px": "Заголовок, пикс.",
        "board_gap_px": "Зазор, пикс.",
    }),
    "output": ("Серия и сохранение", {
        "directory": "Папка результатов",
        "recursive": "Включать подпапки",
        "group_depth": "Глубина группы",
        "allowed_extensions": "Расширения",
        "save_csv": "Таблицы CSV",
        "save_excel": "Книга Excel",
        "save_masks": "Маски и сигнал NPZ",
        "save_overlay": "Снимки с контурами",
        "diagnostics": "Диагностика",
        "image_format": "Формат изображений",
        "continue_on_error": "Пропускать ошибки",
    }),
    "model": ("Модель и устройство", {
        "device": "Устройство", "repository": "Репозиторий", "weights": "Файл весов",
        "revision": "Версия весов",
    }),
}
CHOICES = {
    "device": {"auto": "Автоматически", "cpu": "CPU", "cuda": "CUDA"},
    "diagnostics": {"none": "Выключена", "board": "Панель 2 × 2", "full": "Все панели"},
    "image_format": {"png": "PNG", "tiff": "TIFF"},
    "component_connectivity": {1: "4 соседа", 2: "8 соседей"},
}


class DecimalBox(QDoubleSpinBox):
    """Показывать 0,05 без лишних нулей, сохраняя точность при вводе."""

    def textFromValue(self, value):
        return super().textFromValue(value).rstrip("0").rstrip(self.locale().decimalPoint())


def validation_message(error):
    if not isinstance(error, ValidationError):
        return str(error)
    detail = error.errors()[0]
    group, *fields = detail["loc"]
    title, names = SECTIONS.get(group, (group, {}))
    name = names.get(fields[0], fields[0]) if fields else title
    message = detail["msg"].removeprefix("Value error, ")
    if detail["type"] in ("greater_than", "greater_than_equal"):
        limit = next(iter(detail["ctx"].values()))
        message = f"минимум {limit}" if detail["type"] == "greater_than_equal" else f"нужно больше {limit}"
    return f"{name} — {message}"


class SettingsDock(QDockWidget):
    applied = Signal(object)
    preview = Signal(object)

    def __init__(self, parent):
        super().__init__("Параметры анализа", parent)
        self.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        body = QWidget()
        body.setObjectName("paper")
        self.setWidget(body)
        layout = QVBoxLayout(body)
        self.sections = QComboBox()
        self.pages = QStackedWidget()
        self.fields = {}
        self.timer = QTimer(self, singleShot=True, interval=350)
        self.timer.timeout.connect(self._preview)
        for group, (title, names) in SECTIONS.items():
            self.sections.addItem(title)
            page = QWidget()
            page.setObjectName("paper")
            form = QFormLayout(page)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setVerticalSpacing(12)
            for key, caption in names.items():
                field = self._field(group, key)
                field.setObjectName(key)
                field.setToolTip(key)
                self.fields[group, key] = field
                if key == "directory":
                    choose = button("", "folder", tip="Выбрать папку результатов")
                    choose.clicked.connect(self._folder)
                    field = row(field, choose)
                form.addRow(caption, field)
            hints = {
                "output": "Маски позволяют повторно открыть разметку без нейросети.",
                "metrics": "Предпросмотр использует прежние маски. Новые измерения сохранятся после применения.",
                "visualization": "Параметры шрифта и размера панели относятся к сохраняемым изображениям.",
            }
            if group in hints:
                hint = label(hints[group], "caption")
                hint.setWordWrap(True)
                form.addRow(hint)
            container = QScrollArea()
            container.setWidgetResizable(True)
            container.setWidget(page)
            container.setFrameShape(QScrollArea.Shape.NoFrame)
            self.pages.addWidget(container)
        self.sections.currentIndexChanged.connect(self.pages.setCurrentIndex)
        load = button("Загрузить", "folder")
        save = button("Сохранить", "export")
        load.clicked.connect(self.open_profile)
        save.clicked.connect(self.save_profile)
        self.profile = label("Профиль YAML", "section")
        self.message = label("", "alert")
        self.message.setWordWrap(True)
        apply = button("Применить", primary=True)
        apply.clicked.connect(self.apply)
        cancel = button("Отмена")
        cancel.clicked.connect(self.hide)
        layout.addWidget(self.profile)
        layout.addWidget(row(load, save))
        layout.addSpacing(9)
        layout.addWidget(self.sections)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.message)
        layout.addWidget(row(cancel, apply))
        body.setMinimumWidth(335)
        self.set_config(Config())

    def _field(self, group, key):
        default = getattr(getattr(Config(), group), key)
        if key in CHOICES:
            widget = QComboBox()
            for data, caption in CHOICES[key].items():
                widget.addItem(caption, data)
        elif isinstance(default, bool):
            widget = QCheckBox()
        elif isinstance(default, float):
            widget = DecimalBox()
            widget.setDecimals(12 if key == "normalization_epsilon" else 6)
            upper = 360 if key.startswith("hue") else 1
            widget.setRange(0, 1e6 if key in ("font_scale", "normalization_epsilon") else upper)
            widget.setSingleStep(0.01 if widget.maximum() == 1 else 1)
            if group == "metrics":
                widget.valueChanged.connect(lambda: self.timer.start())
        elif isinstance(default, int) or key == "group_depth":
            widget = QSpinBox()
            widget.setRange(0, 1000000000)
            if key in ("min_area_px", "group_depth"):
                widget.setMinimum(0 if key == "group_depth" else -1)
                widget.setSpecialValueText("Вся папка" if key == "group_depth" else "Без порога")
        else:
            widget = QLineEdit()
            if key == "revision":
                widget.setPlaceholderText("Текущая")
        widget.setMinimumWidth(115)
        return widget

    def set_config(self, config, title="Профиль YAML"):
        self.profile.setText(title)
        self.message.clear()
        for (group, key), widget in self.fields.items():
            value = getattr(getattr(config, group), key)
            if isinstance(widget, QComboBox):
                widget.setCurrentIndex(widget.findData(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(value if value is not None else -1)
            else:
                widget.setText(" ".join(value) if key == "allowed_extensions" else str(value or ""))
        self.timer.stop()

    def config(self):
        data = {}
        for (group, key), widget in self.fields.items():
            if isinstance(widget, QComboBox):
                value = widget.currentData()
            elif isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                value = widget.value() if widget.value() >= 0 else None
                if key == "group_depth" and value == 0:
                    value = None
            else:
                value = widget.text().strip()
                if key == "allowed_extensions":
                    value = value.replace(",", " ").split()
                if not value and key != "revision":
                    raise ValueError(f"Заполните поле «{SECTIONS[group][1][key]}»")
                value = value or None
            data.setdefault(group, {})[key] = value
        return Config.model_validate(data)

    def _preview(self):
        if self.isVisible():
            try:
                self.preview.emit(self.config())
                self.message.clear()
            except ValueError as error:
                self.message.setText(validation_message(error))

    def apply(self):
        self.timer.stop()
        try:
            self.applied.emit(self.config())
        except ValueError as error:
            self.message.setText(validation_message(error))

    def _folder(self):
        path = QFileDialog.getExistingDirectory(self, "Куда сохранять запуски")
        if path:
            self.fields["output", "directory"].setText(path)

    def open_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть профиль", "", "YAML (*.yaml *.yml)")
        if path:
            try:
                self.set_config(load_config(path), Path(path).name)
                self._preview()
            except (OSError, ValueError, YAMLError) as error:
                QMessageBox.warning(self, "Ошибка профиля", str(error))

    def save_profile(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить профиль", "profile.yaml", "YAML (*.yaml)")
        if path:
            try:
                if Path(path).suffix.lower() not in (".yaml", ".yml"):
                    path += ".yaml"
                target = Path(path).resolve()
                if target.name.lower() == "config.yaml" and (target.parent / "metadata.json").exists():
                    raise ValueError("Для профиля выберите другое имя. Этот файл описывает сохранённый анализ.")
                self.config().save(target)
                self.profile.setText(Path(path).name)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Ошибка профиля", str(error))
