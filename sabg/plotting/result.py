from __future__ import annotations

from enum import StrEnum

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sabg.image_analysis import AnalyzedCell, ImageAnalysisResult


class CellMetric(StrEnum):
    CONFIDENCE = "confidence"
    AREA_PX = "area_px"
    CELL_DOMINANCE = "cell_dominance"
    BACKGROUND_DOMINANCE = "background_dominance"
    ABSOLUTE_EXCESS = "absolute_excess"
    RELATIVE_DOMINANCE = "relative_dominance"


def plot_cell_metric(
    result: ImageAnalysisResult,
    *,
    metric: CellMetric | str = CellMetric.RELATIVE_DOMINANCE,
    figsize: tuple[float, float] = (12.0, 5.0),
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Строит значение выбранной метрики для каждой клетки."""
    resolved_metric = CellMetric(metric)
    cell_ids, values = _metric_values(result, resolved_metric)
    figure, ax = _get_axes(figsize=figsize, ax=ax)

    ax.plot(cell_ids, values, marker="o", linestyle="none")
    ax.set_xlabel("Cell ID")
    ax.set_ylabel(resolved_metric.value)
    ax.set_title(result.image_id)
    ax.grid(alpha=0.25)
    return figure, ax


def plot_dominance_distribution(
    result: ImageAnalysisResult,
    *,
    metric: CellMetric | str = CellMetric.RELATIVE_DOMINANCE,
    bins: int = 20,
    figsize: tuple[float, float] = (9.0, 6.0),
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Строит распределение выбранной клеточной метрики."""
    if bins < 1:
        raise ValueError("bins должен быть положительным.")

    resolved_metric = CellMetric(metric)
    _, values = _metric_values(result, resolved_metric)
    figure, ax = _get_axes(figsize=figsize, ax=ax)
    ax.hist(values, bins=bins)
    ax.set_xlabel(resolved_metric.value)
    ax.set_ylabel("Cell count")
    ax.set_title(result.image_id)
    ax.grid(axis="y", alpha=0.25)
    return figure, ax


def _metric_values(
    result: ImageAnalysisResult,
    metric: CellMetric,
) -> tuple[list[int], list[float]]:
    pairs = (
        (cell.cell_id, value)
        for cell in result.cells
        if (value := _cell_metric(cell, metric)) is not None
    )
    cell_ids: list[int] = []
    values: list[float] = []
    for cell_id, value in pairs:
        cell_ids.append(cell_id)
        values.append(value)
    return cell_ids, values


def _cell_metric(
    cell: AnalyzedCell,
    metric: CellMetric,
) -> float | None:
    color = cell.color_analysis
    if metric is CellMetric.CONFIDENCE:
        return cell.detection.confidence
    if metric is CellMetric.AREA_PX:
        return float(cell.detection.area_px)
    if metric is CellMetric.CELL_DOMINANCE:
        return color.cell.dominance
    if metric is CellMetric.BACKGROUND_DOMINANCE:
        return (
            color.background.dominance
            if color.background is not None
            else None
        )
    if metric is CellMetric.ABSOLUTE_EXCESS:
        return color.absolute_excess
    return color.relative_dominance


def _get_axes(
    *,
    figsize: tuple[float, float],
    ax: Axes | None,
) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize, constrained_layout=True)
