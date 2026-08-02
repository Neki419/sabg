from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

BinaryMask = npt.NDArray[np.bool_]


class BackgroundRegionStatus(StrEnum):
    AVAILABLE = "available"
    EMPTY_CELL_MASK = "empty_cell_mask"
    INSUFFICIENT_PIXELS = "insufficient_pixels"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"


@dataclass(frozen=True)
class LocalBackgroundRegion:
    """Пригодная для анализа область локального фона клетки."""

    cell_id: int
    mask: BinaryMask
    pixel_count: int
    candidate_pixel_count: int
    coverage_ratio: float


@dataclass(frozen=True)
class LocalBackgroundResult:
    """Результат построения локального фона одной клетки."""

    cell_id: int
    status: BackgroundRegionStatus
    region: LocalBackgroundRegion | None