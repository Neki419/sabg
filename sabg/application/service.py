from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sabg.diagnostic import ImageDiagnosticRenderer
from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageInput,
)
from sabg.image_sources import FolderImageSource, load_image_file
from sabg.sample_analysis import (
    DuplicateImageIdError,
    EmptySampleError,
    SampleAnalysisPipeline,
    SampleAnalysisResult,
    SampleInfo,
)
from sabg.observability.context import (
    get_log_context,
    logging_context,
)
from sabg.observability.events import log_event
from sabg.observability.summaries import summarize_sample_images
from sabg.observability.timing import timed_stage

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
        self._logger = logging.getLogger(__name__)

    def analyze_sample(
        self,
        *,
        sample_id: str,
        images: Iterable[ImageInput],
        sample_info: SampleInfo | None = None,
    ) -> SampleAnalysisResult:
        """Анализирует образец из произвольного набора изображений."""
        return self._sample_pipeline.analyze(
            sample_id=sample_id,
            images=images,
            sample_info=sample_info,
        )

    def analyze_sample_folder(
        self,
        *,
        folder_path: str | Path,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
    ) -> SampleAnalysisResult:
        """Анализирует образец из папки изображений."""
        folder = Path(folder_path)
        images = self._folder_source.iter_images(
            folder
        )

        return self.analyze_sample(
            sample_id=sample_id or folder.name,
            images=images,
            sample_info=sample_info,
        )

    def analyze_image_path(
        self,
        path: str | Path,
        *,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
    ) -> SampleAnalysisResult:
        """Анализирует один файл как образец из одного изображения."""
        image_path = Path(path)

        return self.analyze_sample(
            sample_id=sample_id or image_path.stem,
            images=(load_image_file(image_path),),
            sample_info=sample_info,
        )

    def analyze_path(
        self,
        path: str | Path,
        *,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
    ) -> SampleAnalysisResult:
        """Анализирует путь к папке изображений или одному файлу."""
        input_path = Path(path)

        if input_path.is_dir():
            return self.analyze_sample_folder(
                folder_path=input_path,
                sample_id=sample_id,
                sample_info=sample_info,
            )

        return self.analyze_image_path(
            input_path,
            sample_id=sample_id,
            sample_info=sample_info,
        )

    def analyze_image_with_diagnostics(
        self,
        image: ImageInput,
    ) -> ImageDiagnosticResult:
        """Анализирует одно изображение и строит визуализацию."""
        timings_ms: dict[str, float] = {}
        calculation = (
            self._image_pipeline.run_with_diagnostics(
                image
            )
        )

        with logging_context(image_id=image.image_id):
            with timed_stage(timings_ms, "visualization"):
                visualization = self._diagnostic_renderer.render(
                    image=image,
                    result=calculation.result,
                    score_map=calculation.diagnostics.score_map,
                )

            log_event(
                self._logger,
                logging.DEBUG,
                "visualization.completed",
                duration_ms=timings_ms["visualization"],
                width_px=image.width_px,
                height_px=image.height_px,
            )

        return ImageDiagnosticResult(
            analysis=calculation.result,
            visualization=visualization,
        )

    def iter_sample_with_diagnostics(
        self,
        *,
        sample_id: str,
        images: Iterable[ImageInput],
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> Iterator[SampleImageDiagnosticResult]:
        """
        Последовательно анализирует изображения образца.

        В памяти одновременно находится диагностика только одного
        изображения, если вызывающий код не сохраняет результаты.
        """
        self._validate_sample_id(sample_id)

        analysis_time = (
            analyzed_at
            if analyzed_at is not None
            else datetime.now(timezone.utc)
        )

        run_id = get_log_context().get("run_id") or str(uuid4())

        with logging_context(
            run_id=run_id,
            sample_id=sample_id,
        ):
            yield from self._iter_sample_with_diagnostics_and_logging(
                sample_id=sample_id,
                sample_info=sample_info,
                images=images,
                analyzed_at=analysis_time,
            )

    def _iter_sample_with_diagnostics_and_logging(
        self,
        *,
        sample_id: str,
        sample_info: SampleInfo | None,
        images: Iterable[ImageInput],
        analyzed_at: datetime,
    ) -> Iterator[SampleImageDiagnosticResult]:
        started_at = perf_counter()
        encountered_image_ids: set[str] = set()
        collected_results: list[ImageDiagnosticResult] = []

        log_event(
            self._logger,
            logging.INFO,
            "sample.analysis.started",
            mode="diagnostic",
            sample_info=sample_info,
            analyzed_at=analyzed_at.isoformat(),
        )

        try:
            for image in images:
                if image.image_id in encountered_image_ids:
                    raise DuplicateImageIdError(
                        sample_id=sample_id,
                        image_id=image.image_id,
                    )

                diagnostic = self.analyze_image_with_diagnostics(
                    image
                )

                collected_results.append(diagnostic)

                yield SampleImageDiagnosticResult(
                    sample_id=sample_id,
                    sample_info=sample_info,
                    analyzed_at=analyzed_at,
                    image=diagnostic,
                )

                encountered_image_ids.add(image.image_id)

            if not collected_results:
                raise EmptySampleError(
                    f"Образец {sample_id!r} "
                    "не содержит изображений."
                )

            log_event(
                self._logger,
                logging.INFO,
                "sample.analysis.completed",
                mode="diagnostic",
                duration_ms=round(
                    (perf_counter() - started_at) * 1000.0,
                    3,
                ),
                **summarize_sample_images(
                    tuple(
                        result.analysis
                        for result in collected_results
                    )
                ),
            )
        except Exception:
            log_event(
                self._logger,
                logging.ERROR,
                "sample.analysis.failed",
                mode="diagnostic",
                duration_ms=round(
                    (perf_counter() - started_at) * 1000.0,
                    3,
                ),
                processed_image_count=len(collected_results),
                exc_info=True,
            )
            raise

    def iter_sample_folder_with_diagnostics(
        self,
        *,
        folder_path: str | Path,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> Iterator[SampleImageDiagnosticResult]:
        """
        Последовательно отдаёт диагностику изображений из папки.
        """
        folder = Path(folder_path)
        images = self._folder_source.iter_images(
            folder
        )

        yield from self.iter_sample_with_diagnostics(
            sample_id=sample_id or folder.name,
            images=images,
            sample_info=sample_info,
            analyzed_at=analyzed_at,
        )

    def analyze_sample_with_diagnostics(
        self,
        *,
        sample_id: str,
        images: Iterable[ImageInput],
        sample_info: SampleInfo | None = None,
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
                sample_id=sample_id,
                images=images,
                sample_info=sample_info,
                analyzed_at=analysis_time,
            )
        )

        return SampleDiagnosticResult(
            sample_id=sample_id,
            sample_info=sample_info,
            analyzed_at=analysis_time,
            images=tuple(
                item.image
                for item in items
            ),
        )

    def analyze_sample_folder_with_diagnostics(
        self,
        *,
        folder_path: str | Path,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> SampleDiagnosticResult:
        """
        Анализирует всю папку и сохраняет диагностику в памяти.
        """
        folder = Path(folder_path)
        images = self._folder_source.iter_images(
            folder
        )

        return self.analyze_sample_with_diagnostics(
            sample_id=sample_id or folder.name,
            images=images,
            sample_info=sample_info,
            analyzed_at=analyzed_at,
        )

    def analyze_image_path_with_diagnostics(
        self,
        path: str | Path,
        *,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> SampleDiagnosticResult:
        """Анализирует один файл с диагностической визуализацией."""
        image_path = Path(path)

        return self.analyze_sample_with_diagnostics(
            sample_id=sample_id or image_path.stem,
            images=(load_image_file(image_path),),
            sample_info=sample_info,
            analyzed_at=analyzed_at,
        )

    def analyze_path_with_diagnostics(
        self,
        path: str | Path,
        *,
        sample_id: str | None = None,
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> SampleDiagnosticResult:
        """Анализирует файл или папку с диагностикой."""
        input_path = Path(path)

        if input_path.is_dir():
            return self.analyze_sample_folder_with_diagnostics(
                folder_path=input_path,
                sample_id=sample_id,
                sample_info=sample_info,
                analyzed_at=analyzed_at,
            )

        return self.analyze_image_path_with_diagnostics(
            input_path,
            sample_id=sample_id,
            sample_info=sample_info,
            analyzed_at=analyzed_at,
        )

    @staticmethod
    def _validate_sample_id(sample_id: str) -> None:
        if not sample_id.strip():
            raise ValueError("sample_id не должен быть пустым.")
