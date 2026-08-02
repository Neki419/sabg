from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

RGBImage = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class ImageDiagnosticVisualization:
    """
    Полный визуальный разбор одного изображения.

    Каждая отдельная панель доступна независимо.
    board_rgb объединяет их в доску 2 × 2.
    """

    detection_overlay_rgb: RGBImage
    analysis_regions_rgb: RGBImage
    pixel_score_rgb: RGBImage
    relative_dominance_rgb: RGBImage

    board_rgb: RGBImage