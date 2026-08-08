# image_analysis/models.py

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sabg.analysis import CellColorAnalysis, PixelScoreMap
from sabg.background.models import LocalBackgroundResult
from sabg.postprocessing.models import CellDetection

RGBImage = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class ImageInput:
    """
    Изображение, передаваемое в вычислительный конвейер.

    pixels_rgb имеет форму [H, W, 3] и dtype uint8.
    image_id используется только для связи результата с источником.
    """

    image_id: str
    pixels_rgb: RGBImage

    @property
    def height_px(self) -> int:
        return int(self.pixels_rgb.shape[0])

    @property
    def width_px(self) -> int:
        return int(self.pixels_rgb.shape[1])

@dataclass(frozen=True)
class AnalyzedCell:
    """Полный результат обработки одной обнаруженной клетки."""

    detection: CellDetection
    background: LocalBackgroundResult
    color_analysis: CellColorAnalysis

    @property
    def cell_id(self) -> int:
        return self.detection.cell_id

@dataclass(frozen=True)
class ImageAnalysisResult:
    """Полный результат анализа одного изображения."""

    image_id: str
    width_px: int
    height_px: int
    cells: tuple[AnalyzedCell, ...]

    @property
    def cell_count(self) -> int:
        return len(self.cells)

    @property
    def is_empty(self) -> bool:
        return not self.cells

@dataclass(frozen=True)
class ImageAnalysisDiagnostics:
    """
    Промежуточные данные для визуальной проверки анализа.

    Эти данные не входят в обычный постоянный результат,
    поскольку могут занимать значительный объём памяти.
    """

    score_map: PixelScoreMap


@dataclass(frozen=True)
class ImageAnalysisCalculation:
    """
    Результат диагностического запуска одного изображения.

    result содержит постоянный результат анализа.
    diagnostics содержит временные данные для визуализации.
    """

    result: ImageAnalysisResult
    diagnostics: ImageAnalysisDiagnostics