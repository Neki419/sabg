from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sabg.image_analysis import ImageAnalysisResult, ImageDiagnostic


def plot_rgb_image(
    image_rgb: np.ndarray,
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (10.0, 10.0),
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Создаёт Figure для одного готового RGB-изображения."""
    _validate_rgb_image(image_rgb)

    if ax is None:
        figure, ax = plt.subplots(
            figsize=figsize,
            constrained_layout=True,
        )
    else:
        figure = ax.figure

    ax.imshow(image_rgb)
    ax.axis("off")
    if title is not None:
        ax.set_title(title)
    return figure, ax


def plot_diagnostic_board(
    value: ImageAnalysisResult | ImageDiagnostic,
    *,
    figsize: tuple[float, float] = (16.0, 16.0),
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    diagnostic = _get_diagnostic(value)
    return plot_rgb_image(
        diagnostic.board_rgb,
        figsize=figsize,
        ax=ax,
    )


def plot_diagnostic_panels(
    value: ImageAnalysisResult | ImageDiagnostic,
    *,
    figsize: tuple[float, float] = (16.0, 14.0),
) -> tuple[Figure, tuple[Axes, Axes, Axes, Axes]]:
    diagnostic = _get_diagnostic(value)
    panels = (
        ("Detection", diagnostic.detection_overlay_rgb),
        ("Analysis regions", diagnostic.analysis_regions_rgb),
        ("Pixel score", diagnostic.pixel_score_rgb),
        ("Relative dominance", diagnostic.relative_dominance_rgb),
    )
    figure, axes_array = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=figsize,
        constrained_layout=True,
    )
    axes = tuple(axes_array.ravel())

    for ax, (title, image_rgb) in zip(axes, panels, strict=True):
        _validate_rgb_image(image_rgb)
        ax.imshow(image_rgb)
        ax.set_title(title)
        ax.axis("off")

    return figure, (axes[0], axes[1], axes[2], axes[3])


def _get_diagnostic(
    value: ImageAnalysisResult | ImageDiagnostic,
) -> ImageDiagnostic:
    if isinstance(value, ImageDiagnostic):
        return value
    if value.diagnostic is None:
        raise ValueError(
            "Результат не содержит диагностику. Запустите анализ с "
            "include_diagnostic=True."
        )
    return value.diagnostic


def _validate_rgb_image(image_rgb: np.ndarray) -> None:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            "Ожидалось RGB-изображение формы [H, W, 3], "
            f"получено {image_rgb.shape}."
        )
    if image_rgb.dtype != np.uint8:
        raise ValueError(
            "Ожидалось изображение с dtype uint8, "
            f"получен {image_rgb.dtype}."
        )
