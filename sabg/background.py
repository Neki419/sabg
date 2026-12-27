"""Локальный фон в кольце вокруг контура каждой клетки."""

import cv2
import numpy as np

from .config import BackgroundConfig
from .structures import Cell


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius == 0:
        return mask
    width = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def find_backgrounds(cells: list[Cell], config: BackgroundConfig) -> None:
    """Обновить фон всех клеток на снимке и сбросить зависимые от него измерения."""
    if not cells:
        return

    occupied = np.zeros_like(cells[0].mask)
    for cell in cells:
        occupied |= cell.mask
    forbidden = _dilate(occupied, config.cell_exclusion_buffer_px)

    for cell in cells:
        cell.metrics = None
        cell.background_mask = None
        cell.background_candidate_pixel_count = None
        cell.background_coverage_ratio = None
        if not cell.mask.any():
            cell.background_status = "empty_cell_mask"
            continue

        outer = _dilate(cell.mask, config.outer_radius_px)
        inner = _dilate(cell.mask, config.inner_radius_px)
        ring = outer & ~inner
        background = ring & ~forbidden
        candidates = int(ring.sum())
        count = int(background.sum())
        coverage = count / candidates if candidates else 0.0

        if count < config.minimum_pixel_count:
            cell.background_status = "insufficient_pixels"
        elif coverage < config.minimum_coverage_ratio:
            cell.background_status = "insufficient_coverage"
        else:
            cell.background_status = "available"
            cell.background_mask = background
            cell.background_candidate_pixel_count = candidates
            cell.background_coverage_ratio = coverage
