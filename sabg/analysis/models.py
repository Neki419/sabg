from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatMap = npt.NDArray[np.float32]
BinaryMask = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class PixelScoreMap:
    """
    Карта сине-зелёного сигнала изображения.

    values имеет форму [H, W].
    Каждое значение находится в диапазоне [0, 1].
    """

    values: FloatMap

    @property
    def image_shape(self) -> tuple[int, int]:
        height, width = self.values.shape
        return height, width

@dataclass(frozen=True)
class RegionDominance:
    """Показатели сине-зелёного сигнала внутри одной области."""

    total_pixel_count: int
    positive_pixel_count: int

    positive_area_fraction: float
    mean_positive_score: float

    dominance: float

class CellColorAnalysisStatus(StrEnum):
    COMPLETE = "complete"
    BACKGROUND_UNAVAILABLE = "background_unavailable"


@dataclass(frozen=True)
class CellColorAnalysis:
    """Результат цветового анализа одной клетки."""

    cell_id: int
    status: CellColorAnalysisStatus

    cell: RegionDominance
    background: RegionDominance | None

    absolute_excess: float | None
    relative_dominance: float | None