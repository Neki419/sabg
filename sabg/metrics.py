"""Расчёт цветового сигнала. Входные изображения RGB, диапазон каналов 0…255."""

from dataclasses import replace

import cv2
import numpy as np

from .config import MetricsConfig
from .structures import Cell, CellMetrics, ImageResult, RegionMetrics


def _ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def calculate_score_map(image: np.ndarray, config: MetricsConfig) -> np.ndarray:
    """Сигнал пикселя S = вес оттенка × вес насыщенности × вес яркости."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Ожидается RGB-изображение uint8 размера H × W × 3")

    rgb = image.astype(np.float32) / 255.0
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))

    low, high = config.hue_min_deg, config.hue_max_deg
    margin = config.hue_transition_margin_deg
    hue_score = ((hue >= low) & (hue <= high)).astype(np.float32)
    if margin:
        left = (hue >= low - margin) & (hue < low)
        right = (hue > high) & (hue <= high + margin)
        hue_score[left] = (hue[left] - (low - margin)) / margin
        hue_score[right] = ((high + margin) - hue[right]) / margin

    sat_score = _ramp(saturation, config.saturation_minimum, config.saturation_full_score)
    value_score = _ramp(value, config.value_minimum, config.value_full_score)
    return np.clip(hue_score * sat_score * value_score, 0.0, 1.0)


def calculate_region_metrics(
    score_map: np.ndarray, mask: np.ndarray, config: MetricsConfig
) -> RegionMetrics:
    """D = доля пикселей с S ≥ порога × среднее S среди этих пикселей."""
    if mask.dtype != np.bool_ or mask.shape != score_map.shape:
        raise ValueError("Нужна булева маска того же размера, что и карта сигнала")
    scores = score_map[mask]
    if not scores.size:
        raise ValueError("Невозможно измерить пустую область")

    positive = scores[scores >= config.positive_pixel_threshold]
    fraction = positive.size / scores.size
    mean = float(positive.mean(dtype=np.float64)) if positive.size else 0.0
    return RegionMetrics(scores.size, positive.size, fraction, mean, fraction * mean)


def calculate_relative_dominance(
    cell: float, background: float, config: MetricsConfig
) -> float:
    """D_rel = max(0, D_cell − D_bg) / (1 − D_bg + ε)."""
    excess = max(0.0, cell - background)
    return float(np.clip(excess / (1.0 - background + config.normalization_epsilon), 0, 1))


def calculate_cell_metrics(
    cells: list[Cell], score_map: np.ndarray, config: MetricsConfig
) -> None:
    """Заполнить измерения клеток. Без локального фона D_rel не определено."""
    for cell in cells:
        inside = calculate_region_metrics(score_map, cell.analysis_mask, config)
        if cell.background_mask is None:
            cell.metrics = CellMetrics(inside, None, None, None)
            continue

        bg = calculate_region_metrics(score_map, cell.background_mask, config)
        cell.metrics = CellMetrics(
            cell=inside,
            background=bg,
            absolute_excess=max(0.0, inside.dominance - bg.dominance),
            relative_dominance=calculate_relative_dominance(inside.dominance, bg.dominance, config),
        )


def recalculate(result: ImageResult, metrics: MetricsConfig | None = None) -> ImageResult:
    """Создать новые измерения, используя уже найденные контуры и фон."""
    config = result.config.model_copy(deep=True)
    if metrics is not None:
        config.metrics = metrics.model_copy(deep=True)
    cells = [replace(cell) for cell in result.cells]
    score_map = calculate_score_map(result.image, config.metrics)
    calculate_cell_metrics(cells, score_map, config.metrics)
    return replace(result, cells=cells, score_map=score_map, config=config)
