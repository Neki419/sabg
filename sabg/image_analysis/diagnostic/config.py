from __future__ import annotations

from pydantic import Field

from sabg.config.base import ConfigModel


class DiagnosticsConfig(ConfigModel):
    """Настройки включения диагностики в возвращаемый результат."""

    enabled: bool = False


class VisualizationConfig(ConfigModel):
    """Настройки диагностической визуализации изображения."""

    overlay_alpha: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Прозрачность заливки масок.",
    )

    contour_thickness_px: int = Field(
        default=2,
        ge=1,
        description="Толщина контуров после масштабирования панели.",
    )

    font_scale: float = Field(
        default=0.65,
        gt=0.0,
        description="Размер подписей после масштабирования панели.",
    )

    font_thickness_px: int = Field(
        default=1,
        ge=1,
        description="Толщина текста после масштабирования панели.",
    )

    draw_cell_ids: bool = Field(
        default=True,
        description="Рисовать идентификаторы клеток.",
    )

    draw_confidence: bool = Field(
        default=False,
        description="Добавлять уверенность модели к идентификатору.",
    )

    draw_relative_dominance: bool = Field(
        default=False,
        description="Добавлять D_rel к идентификатору клетки.",
    )

    maximum_panel_side_px: int = Field(
        default=900,
        ge=200,
        description=(
            "Максимальный размер стороны одной панели "
            "в собранной диагностической доске."
        ),
    )

    title_height_px: int = Field(
        default=40,
        ge=20,
        description="Высота заголовка панели.",
    )

    board_gap_px: int = Field(
        default=8,
        ge=0,
        description="Расстояние между панелями доски.",
    )
