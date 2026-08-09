"""Создание Matplotlib-графиков без анализа и сохранения файлов."""

from .diagnostic import (
    plot_diagnostic_board,
    plot_diagnostic_panels,
    plot_rgb_image,
)
from .result import (
    CellMetric,
    plot_cell_metric,
    plot_dominance_distribution,
)

__all__ = [
    "CellMetric",
    "plot_cell_metric",
    "plot_diagnostic_board",
    "plot_diagnostic_panels",
    "plot_dominance_distribution",
    "plot_rgb_image",
]
