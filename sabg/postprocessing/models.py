from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

BinaryMask = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class BoundingBox:
    """Ограничивающий прямоугольник в координатах изображения."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class CellMasks:
    """
    Две версии маски одной клетки.

    segmentation_mask сохраняет исходную форму, полученную
    из вероятностной маски модели.

    analysis_mask исключает пограничные пиксели и используется
    для расчёта цветовых показателей внутри клетки.
    """

    segmentation_mask: BinaryMask
    analysis_mask: BinaryMask


@dataclass(frozen=True)
class CellDetection:
    """Обнаруженная и прошедшая фильтрацию клетка."""

    cell_id: int
    class_label: int
    confidence: float
    box: BoundingBox
    segmentation_mask: BinaryMask
    analysis_mask: BinaryMask

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass(frozen=True)
class CellDetectionResult:
    """Результат обнаружения клеток на одном изображении."""

    image_height_px: int
    image_width_px: int
    cells: tuple[CellDetection, ...]

    @property
    def is_empty(self) -> bool:
        return not self.cells