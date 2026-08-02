from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from sabg.image_analysis import ImageInput
from sabg.image_sources import FolderImageSource
from sabg.sample_analysis import (
    SampleAnalysisPipeline,
    SampleAnalysisResult,
    SampleDescriptor,
)


class AnalysisService:
    """
    Предоставляет основные пользовательские сценарии анализа.

    Сервис координирует готовые компоненты, но не реализует
    алгоритмы сегментации и анализа клеток.
    """

    def __init__(
        self,
        *,
        sample_pipeline: SampleAnalysisPipeline,
        folder_source: FolderImageSource,
    ) -> None:
        self._sample_pipeline = sample_pipeline
        self._folder_source = folder_source

    def analyze_sample(
        self,
        *,
        sample: SampleDescriptor,
        images: Iterable[ImageInput],
    ) -> SampleAnalysisResult:
        """Анализирует образец из произвольного набора изображений."""
        return self._sample_pipeline.analyze(
            sample=sample,
            images=images,
        )

    def analyze_sample_folder(
        self,
        *,
        sample: SampleDescriptor,
        folder_path: str | Path,
    ) -> SampleAnalysisResult:
        """Анализирует образец, изображения которого лежат в папке."""
        images = self._folder_source.iter_images(
            folder_path
        )

        return self.analyze_sample(
            sample=sample,
            images=images,
        )