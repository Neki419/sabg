from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from sabg.postprocessing.models import BinaryMask, CellDetection

from .config import LocalBackgroundConfig
from .models import (
    BackgroundRegionStatus,
    LocalBackgroundRegion,
    LocalBackgroundResult,
)


class LocalBackgroundBuilder:
    """Строит локальную фоновую область для каждой клетки."""

    def __init__(self, config: LocalBackgroundConfig) -> None:
        self._config = config

    def build(
        self,
        cells: Sequence[CellDetection],
    ) -> tuple[LocalBackgroundResult, ...]:
        if not cells:
            return ()

        image_shape = _validate_cell_masks(cells)

        all_cells_mask = _build_cell_union(
            cells,
            image_shape=image_shape,
        )

        forbidden_mask = _dilate_mask(
            all_cells_mask,
            radius_px=self._config.cell_exclusion_buffer_px,
        )

        return tuple(
            self._build_for_cell(
                cell,
                forbidden_mask=forbidden_mask,
            )
            for cell in cells
        )

    def _build_for_cell(
        self,
        cell: CellDetection,
        *,
        forbidden_mask: BinaryMask,
    ) -> LocalBackgroundResult:
        cell_mask = cell.segmentation_mask

        if not cell_mask.any():
            return LocalBackgroundResult(
                cell_id=cell.cell_id,
                status=BackgroundRegionStatus.EMPTY_CELL_MASK,
                region=None,
            )

        candidate_mask = _build_ring(
            cell_mask,
            inner_radius_px=self._config.inner_radius_px,
            outer_radius_px=self._config.outer_radius_px,
        )

        candidate_pixel_count = int(
            np.count_nonzero(candidate_mask)
        )

        clean_mask = np.logical_and(
            candidate_mask,
            np.logical_not(forbidden_mask),
        )

        pixel_count = int(np.count_nonzero(clean_mask))

        if pixel_count < self._config.minimum_pixel_count:
            return LocalBackgroundResult(
                cell_id=cell.cell_id,
                status=BackgroundRegionStatus.INSUFFICIENT_PIXELS,
                region=None,
            )

        coverage_ratio = (
            pixel_count / candidate_pixel_count
            if candidate_pixel_count > 0
            else 0.0
        )

        if coverage_ratio < self._config.minimum_coverage_ratio:
            return LocalBackgroundResult(
                cell_id=cell.cell_id,
                status=BackgroundRegionStatus.INSUFFICIENT_COVERAGE,
                region=None,
            )

        region = LocalBackgroundRegion(
            cell_id=cell.cell_id,
            mask=clean_mask,
            pixel_count=pixel_count,
            candidate_pixel_count=candidate_pixel_count,
            coverage_ratio=coverage_ratio,
        )

        return LocalBackgroundResult(
            cell_id=cell.cell_id,
            status=BackgroundRegionStatus.AVAILABLE,
            region=region,
        )

def _build_ring(
    cell_mask: BinaryMask,
    *,
    inner_radius_px: int,
    outer_radius_px: int,
) -> BinaryMask:
    inner_mask = _dilate_mask(
        cell_mask,
        radius_px=inner_radius_px,
    )
    outer_mask = _dilate_mask(
        cell_mask,
        radius_px=outer_radius_px,
    )

    return np.logical_and(
        outer_mask,
        np.logical_not(inner_mask),
    )


def _dilate_mask(
    mask: BinaryMask,
    *,
    radius_px: int,
) -> BinaryMask:
    if radius_px == 0:
        return mask.copy()

    kernel_size = 2 * radius_px + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    dilated = cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=1,
    )

    return dilated.astype(np.bool_)


def _build_cell_union(
    cells: Sequence[CellDetection],
    *,
    image_shape: tuple[int, int],
) -> BinaryMask:
    union_mask = np.zeros(
        image_shape,
        dtype=np.bool_,
    )

    for cell in cells:
        np.logical_or(
            union_mask,
            cell.segmentation_mask,
            out=union_mask,
        )

    return union_mask


def _validate_cell_masks(
    cells: Sequence[CellDetection],
) -> tuple[int, int]:
    expected_shape = cells[0].segmentation_mask.shape

    if len(expected_shape) != 2:
        raise ValueError(
            "Маска клетки должна иметь форму [H, W], "
            f"получена {expected_shape}."
        )

    for cell in cells:
        actual_shape = cell.segmentation_mask.shape

        if actual_shape != expected_shape:
            raise ValueError(
                "Все маски клеток должны иметь одинаковый размер. "
                f"Ожидался {expected_shape}, получен {actual_shape} "
                f"для клетки {cell.cell_id}."
            )

    return expected_shape