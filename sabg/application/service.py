from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sabg.batch_processing import (
    BatchAnalysisRunner,
    DiagnosticsMode,
    ImageAnalysisTask,
    ImageTaskOutcome,
)
from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageAnalysisResult,
    ImageInput,
)
from sabg.image_io import load_image_file


class AnalysisService:
    """
    Тонкий фасад над одиночным и пакетным анализом.

    Сервис не обходит папки и не пишет файлы сам: для набора изображений
    он делегирует работу BatchAnalysisRunner.
    """

    def __init__(
        self,
        *,
        image_pipeline: ImageAnalysisPipeline,
        batch_runner: BatchAnalysisRunner,
        diagnostic_enabled: bool = False,
    ) -> None:
        self._image_pipeline = image_pipeline
        self._batch_runner = batch_runner
        self._diagnostic_enabled = diagnostic_enabled

    def analyze_image(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool | None = None,
    ) -> ImageAnalysisResult:
        """Анализирует уже загруженное изображение."""
        return self._image_pipeline.run(
            image,
            include_diagnostic=self._use_diagnostic(
                include_diagnostic
            ),
        )

    def analyze_image_path(
        self,
        path: str | Path,
        *,
        include_diagnostic: bool | None = None,
    ) -> ImageAnalysisResult:
        """Загружает и анализирует один файл изображения."""
        image = load_image_file(Path(path))
        return self.analyze_image(
            image,
            include_diagnostic=include_diagnostic,
        )

    def analyze_folder(
        self,
        folder_path: str | Path,
        *,
        output_directory: str | Path | None = None,
        diagnostics_mode: DiagnosticsMode | None = None,
    ) -> Iterator[ImageTaskOutcome]:
        """
        Анализирует папку изображений и пишет результаты на диск.

        Возвращает лёгкие outcomes, а численные результаты лежат в JSONL.
        """
        yield from self._batch_runner.run_folder(
            folder_path,
            output_directory=output_directory,
            diagnostics_mode=diagnostics_mode,
        )

    def analyze_tasks(
        self,
        tasks: tuple[ImageAnalysisTask, ...],
        *,
        output_directory: str | Path | None = None,
        diagnostics_mode: DiagnosticsMode | None = None,
        source_path: str | Path | None = None,
    ) -> Iterator[ImageTaskOutcome]:
        """
        Анализирует заранее собранный набор задач.

        Удобно для тестов, notebook-демо и запуска выбранной части датасета.
        """
        yield from self._batch_runner.run(
            tasks,
            output_directory=output_directory,
            diagnostics_mode=diagnostics_mode,
            source_path=Path(source_path) if source_path is not None else None,
        )

    def _use_diagnostic(
        self,
        include_diagnostic: bool | None,
    ) -> bool:
        """Применяет дефолт диагностики из конфига одиночного анализа."""
        if include_diagnostic is None:
            return self._diagnostic_enabled

        return include_diagnostic
