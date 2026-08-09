from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageAnalysisResult,
    ImageInput,
)
from sabg.image_sources import FolderImageSource, load_image_file
from sabg.observability.context import logging_context
from sabg.observability.events import log_event


class AnalysisService:
    """Запускает анализ изображений из памяти, файла или папки."""

    def __init__(
        self,
        *,
        image_pipeline: ImageAnalysisPipeline,
        folder_source: FolderImageSource,
    ) -> None:
        self._image_pipeline = image_pipeline
        self._folder_source = folder_source
        self._logger = logging.getLogger(__name__)

    def analyze_image(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool = False,
    ) -> ImageAnalysisResult:
        """Анализирует уже загруженное изображение."""
        return self._image_pipeline.run(
            image,
            include_diagnostic=include_diagnostic,
        )

    def analyze_image_path(
        self,
        path: str | Path,
        *,
        include_diagnostic: bool = False,
    ) -> ImageAnalysisResult:
        """Загружает и анализирует один файл изображения."""
        image_path = Path(path)
        image = load_image_file(image_path)

        with logging_context(
            run_id=str(uuid4()),
            source_path=image_path,
            source_type="file",
        ):
            return self.analyze_image(
                image,
                include_diagnostic=include_diagnostic,
            )

    def iter_images(
        self,
        images: Iterable[ImageInput],
        *,
        include_diagnostic: bool = False,
    ) -> Iterator[ImageAnalysisResult]:
        """Последовательно анализирует произвольный набор изображений."""
        yield from self._iter_run(
            images,
            include_diagnostic=include_diagnostic,
            source_type="iterable",
        )

    def iter_folder(
        self,
        folder_path: str | Path,
        *,
        include_diagnostic: bool = False,
    ) -> Iterator[ImageAnalysisResult]:
        """Последовательно загружает и анализирует изображения папки."""
        folder = Path(folder_path)
        yield from self._iter_run(
            self._folder_source.iter_images(folder),
            include_diagnostic=include_diagnostic,
            source_type="folder",
            source_path=folder,
        )

    def iter_path(
        self,
        path: str | Path,
        *,
        include_diagnostic: bool = False,
    ) -> Iterator[ImageAnalysisResult]:
        """Анализирует один файл или все изображения папки."""
        input_path = Path(path)

        if input_path.is_dir():
            yield from self.iter_folder(
                input_path,
                include_diagnostic=include_diagnostic,
            )
            return

        yield self.analyze_image_path(
            input_path,
            include_diagnostic=include_diagnostic,
        )

    def _iter_run(
        self,
        images: Iterable[ImageInput],
        *,
        include_diagnostic: bool,
        source_type: str,
        source_path: Path | None = None,
    ) -> Iterator[ImageAnalysisResult]:
        run_id = str(uuid4())
        started_at = perf_counter()
        image_count = 0
        empty_image_count = 0
        cell_count = 0

        with logging_context(
            run_id=run_id,
            source_type=source_type,
            source_path=source_path,
        ):
            log_event(
                self._logger,
                logging.INFO,
                "analysis.run.started",
                diagnostic_enabled=include_diagnostic,
            )

            try:
                for image in images:
                    result = self.analyze_image(
                        image,
                        include_diagnostic=include_diagnostic,
                    )
                    image_count += 1
                    empty_image_count += int(result.is_empty)
                    cell_count += result.cell_count
                    yield result

                log_event(
                    self._logger,
                    logging.INFO,
                    "analysis.run.completed",
                    duration_ms=self._elapsed_ms(started_at),
                    image_count=image_count,
                    empty_image_count=empty_image_count,
                    cell_count=cell_count,
                )
            except Exception:
                log_event(
                    self._logger,
                    logging.ERROR,
                    "analysis.run.failed",
                    duration_ms=self._elapsed_ms(started_at),
                    processed_image_count=image_count,
                    empty_image_count=empty_image_count,
                    cell_count=cell_count,
                    exc_info=True,
                )
                raise

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((perf_counter() - started_at) * 1000.0, 3)
