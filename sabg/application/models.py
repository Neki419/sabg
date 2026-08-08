from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sabg.image_analysis import ImageAnalysisResult
from sabg.sample_analysis import (
    SampleAnalysisResult,
    SampleInfo,
)
from sabg.diagnostic import ImageDiagnostic


@dataclass(frozen=True)
class ImageDiagnosticResult:
    """Анализ одного изображения вместе с визуализацией."""

    analysis: ImageAnalysisResult
    visualization: ImageDiagnostic


@dataclass(frozen=True)
class SampleImageDiagnosticResult:
    """
    Диагностика одного изображения с информацией об образце.

    Используется при потоковой обработке папки.
    """

    sample_id: str
    sample_info: SampleInfo | None
    analyzed_at: datetime
    image: ImageDiagnosticResult


@dataclass(frozen=True)
class SampleDiagnosticResult:
    """
    Полная диагностика одного образца.

    Может занимать значительный объём памяти, поскольку содержит
    визуализации всех изображений.
    """

    sample_id: str
    sample_info: SampleInfo | None
    analyzed_at: datetime
    images: tuple[ImageDiagnosticResult, ...]

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def cell_count(self) -> int:
        return sum(
            image.analysis.cell_count
            for image in self.images
        )

    @property
    def analysis(self) -> SampleAnalysisResult:
        """
        Возвращает обычный результат образца без повторного анализа.
        """
        return SampleAnalysisResult(
            sample_id=self.sample_id,
            sample_info=self.sample_info,
            analyzed_at=self.analyzed_at,
            images=tuple(
                image.analysis
                for image in self.images
            ),
        )
