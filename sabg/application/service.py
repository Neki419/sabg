from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path

from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageInput,
)
from sabg.image_sources import FolderImageSource
from sabg.sample_analysis import (
    DuplicateImageIdError,
    EmptySampleError,
    SampleAnalysisPipeline,
    SampleAnalysisResult,
    SampleDescriptor,
)
from sabg.visualization import ImageDiagnosticRenderer

from .models import (
    ImageDiagnosticResult,
    SampleDiagnosticResult,
    SampleImageDiagnosticResult,
)


class AnalysisService:
    """
    Предоставляет основные пользовательские сценарии анализа.

    Поддерживает обычный и диагностический анализ изображений
    и биологических образцов.
    """

    def __init__(
        self,
        *,
        image_pipeline: ImageAnalysisPipeline,
        sample_pipeline: SampleAnalysisPipeline,
        folder_source: FolderImageSource,
        diagnostic_renderer: ImageDiagnosticRenderer,
    ) -> None:
        self._image_pipeline = image_pipeline
        self._sample_pipeline = sample_pipeline
        self._folder_source = folder_source
        self._diagnostic_renderer = diagnostic_renderer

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
        """Анализирует образец из папки изображений."""
        images = self._folder_source.iter_images(
            folder_path
        )

        return self.analyze_sample(
            sample=sample,
            images=images,
        )

    def analyze_image_with_diagnostics(
        self,
        image: ImageInput,
    ) -> ImageDiagnosticResult:
        """Анализирует одно изображение и строит визуализацию."""
        calculation = (
            self._image_pipeline.run_with_diagnostics(
                image
            )
        )

        visualization = self._diagnostic_renderer.render(
            image=image,
            result=calculation.result,
            score_map=calculation.diagnostics.score_map,
        )

        return ImageDiagnosticResult(
            analysis=calculation.result,
            visualization=visualization,
        )

    def iter_sample_with_diagnostics(
        self,
        *,
        sample: SampleDescriptor,
        images: Iterable[ImageInput],
        analyzed_at: datetime | None = None,
    ) -> Iterator[SampleImageDiagnosticResult]:
        """
        Последовательно анализирует изображения образца.

        В памяти одновременно находится диагностика только одного
        изображения, если вызывающий код не сохраняет результаты.
        """
        analysis_time = (
            analyzed_at
            if analyzed_at is not None
            else datetime.now(timezone.utc)
        )

        encountered_image_ids: set[str] = set()
        image_found = False

        for image in images:
            image_found = True

            if image.image_id in encountered_image_ids:
                raise DuplicateImageIdError(
                    sample_id=sample.sample_id,
                    image_id=image.image_id,
                )

            diagnostic = self.analyze_image_with_diagnostics(
                image
            )

            yield SampleImageDiagnosticResult(
                sample=sample,
                analyzed_at=analysis_time,
                image=diagnostic,
            )

            encountered_image_ids.add(image.image_id)

        if not image_found:
            raise EmptySampleError(
                f"Образец {sample.sample_id!r} "
                "не содержит изображений."
            )

    def iter_sample_folder_with_diagnostics(
        self,
        *,
        sample: SampleDescriptor,
        folder_path: str | Path,
        analyzed_at: datetime | None = None,
    ) -> Iterator[SampleImageDiagnosticResult]:
        """
        Последовательно отдаёт диагностику изображений из папки.
        """
        images = self._folder_source.iter_images(
            folder_path
        )

        yield from self.iter_sample_with_diagnostics(
            sample=sample,
            images=images,
            analyzed_at=analyzed_at,
        )

    def analyze_sample_with_diagnostics(
        self,
        *,
        sample: SampleDescriptor,
        images: Iterable[ImageInput],
        analyzed_at: datetime | None = None,
    ) -> SampleDiagnosticResult:
        """
        Анализирует образец и сохраняет всю диагностику в памяти.

        Для больших наборов предпочтительнее
        iter_sample_with_diagnostics().
        """
        analysis_time = (
            analyzed_at
            if analyzed_at is not None
            else datetime.now(timezone.utc)
        )

        items = tuple(
            self.iter_sample_with_diagnostics(
                sample=sample,
                images=images,
                analyzed_at=analysis_time,
            )
        )

        return SampleDiagnosticResult(
            sample=sample,
            analyzed_at=analysis_time,
            images=tuple(
                item.image
                for item in items
            ),
        )

    def analyze_sample_folder_with_diagnostics(
        self,
        *,
        sample: SampleDescriptor,
        folder_path: str | Path,
        analyzed_at: datetime | None = None,
    ) -> SampleDiagnosticResult:
        """
        Анализирует всю папку и сохраняет диагностику в памяти.
        """
        images = self._folder_source.iter_images(
            folder_path
        )

        return self.analyze_sample_with_diagnostics(
            sample=sample,
            images=images,
            analyzed_at=analyzed_at,
        )