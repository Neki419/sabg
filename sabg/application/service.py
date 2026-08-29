from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sabg.batch_processing import (
    BatchAnalysisRunner,
    DiagnosticsMode,
    ImageTaskOutcome,
    collect_folder_tasks,
)
from sabg.export.exporter import ExportSession, ResultExporter
from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageAnalysisResult,
    ImageInput,
)
from sabg.image_io import load_image_file
from sabg.observability.context import logging_context
from sabg.observability.events import log_event


class AnalysisService:
    """Запускает анализ и опциональный экспорт изображений."""

    def __init__(
        self,
        *,
        image_pipeline: ImageAnalysisPipeline,
        result_exporter: ResultExporter,
        batch_runner: BatchAnalysisRunner,
        diagnostic_enabled: bool = False,
    ) -> None:
        self._image_pipeline = image_pipeline
        self._result_exporter = result_exporter
        self._batch_runner = batch_runner
        self._diagnostic_enabled = diagnostic_enabled
        self._logger = logging.getLogger(__name__)

    def analyze_image(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool | None = None,
        export: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> ImageAnalysisResult:
        """Анализирует уже загруженное изображение."""
        return self._single_result(
            self._iter_run(
                (image,),
                include_diagnostic=include_diagnostic,
                export=export,
                output_directory=output_directory,
                source_type="iterable",
            )
        )

    def analyze_image_path(
        self,
        path: str | Path,
        *,
        include_diagnostic: bool | None = None,
        export: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> ImageAnalysisResult:
        """Загружает и анализирует один файл изображения."""
        image_path = Path(path)
        return self._single_result(
            self._iter_run(
                (load_image_file(image_path),),
                include_diagnostic=include_diagnostic,
                export=export,
                output_directory=output_directory,
                source_type="file",
                source_path=image_path,
            )
        )

    def iter_images(
        self,
        images: Iterable[ImageInput],
        *,
        include_diagnostic: bool | None = None,
        export: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> Iterator[ImageAnalysisResult]:
        """Последовательно анализирует произвольный набор изображений."""
        yield from self._iter_run(
            images,
            include_diagnostic=include_diagnostic,
            export=export,
            output_directory=output_directory,
            source_type="iterable",
        )

    def iter_folder(
        self,
        folder_path: str | Path,
        *,
        include_diagnostic: bool | None = None,
        export: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> Iterator[ImageAnalysisResult]:
        """Последовательно загружает и анализирует изображения папки."""
        folder = Path(folder_path)
        tasks = collect_folder_tasks(
            folder,
            self._batch_runner.config,
        )
        yield from self._iter_run(
            (
                load_image_file(
                    task.image_path,
                    image_id=task.task_id,
                )
                for task in tasks
            ),
            include_diagnostic=include_diagnostic,
            export=export,
            output_directory=output_directory,
            source_type="folder",
            source_path=folder,
        )

    def iter_batch_folder(
        self,
        folder_path: str | Path,
        *,
        output_directory: str | Path,
        diagnostics_mode: DiagnosticsMode | None = None,
    ) -> Iterator[ImageTaskOutcome]:
        """Последовательно анализирует дерево папок и пишет JSONL."""
        yield from self._batch_runner.run_folder(
            folder_path,
            output_directory=output_directory,
            diagnostics_mode=diagnostics_mode,
        )

    def iter_path(
        self,
        path: str | Path,
        *,
        include_diagnostic: bool | None = None,
        export: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> Iterator[ImageAnalysisResult]:
        """Анализирует один файл или все изображения папки."""
        input_path = Path(path)

        if input_path.is_dir():
            yield from self.iter_folder(
                input_path,
                include_diagnostic=include_diagnostic,
                export=export,
                output_directory=output_directory,
            )
            return

        yield self.analyze_image_path(
            input_path,
            include_diagnostic=include_diagnostic,
            export=export,
            output_directory=output_directory,
        )

    def _iter_run(
        self,
        images: Iterable[ImageInput],
        *,
        include_diagnostic: bool | None,
        export: bool | None,
        output_directory: str | Path | None,
        source_type: str,
        source_path: Path | None = None,
    ) -> Iterator[ImageAnalysisResult]:
        run_id = str(uuid4())
        started_at = perf_counter()
        stats = _AnalysisRunStats()
        options = self._build_run_options(
            include_diagnostic=include_diagnostic,
            export=export,
        )
        export_context = self._export_context(
            enabled=options.export_enabled,
            run_id=run_id,
            source_type=source_type,
            source_path=source_path,
            output_directory=output_directory,
        )

        planned_output_directory = (
            export_context.output_directory
            if isinstance(export_context, ExportSession)
            else None
        )

        with logging_context(
            run_id=run_id,
            source_type=source_type,
            source_path=source_path,
        ):
            log_event(
                self._logger,
                logging.INFO,
                "analysis.run.started",
                diagnostic_enabled=options.return_diagnostic,
                diagnostic_export_enabled=(
                    options.export_enabled
                    and self._result_exporter.config.diagnostics.enabled
                ),
                export_enabled=options.export_enabled,
                output_directory=planned_output_directory,
            )

            completed_session: ExportSession | None = None
            try:
                with export_context as export_session:
                    for image in images:
                        result = self._analyze_image_for_run(
                            image,
                            options=options,
                            export_session=export_session,
                        )

                        stats.add(result)
                        yield self._result_for_caller(result, options)

                    completed_session = export_session

                log_event(
                    self._logger,
                    logging.INFO,
                    "analysis.run.completed",
                    duration_ms=self._elapsed_ms(started_at),
                    image_count=stats.image_count,
                    empty_image_count=stats.empty_image_count,
                    cell_count=stats.cell_count,
                    exported_files=(
                        len(completed_session.numerical_paths)
                        + len(completed_session.diagnostic_paths)
                        if completed_session is not None
                        else 0
                    ),
                )
            except Exception:
                log_event(
                    self._logger,
                    logging.ERROR,
                    "analysis.run.failed",
                    duration_ms=self._elapsed_ms(started_at),
                    processed_image_count=stats.image_count,
                    empty_image_count=stats.empty_image_count,
                    cell_count=stats.cell_count,
                    exc_info=True,
                )
                raise

    def _build_run_options(
        self,
        *,
        include_diagnostic: bool | None,
        export: bool | None,
    ) -> _AnalysisRunOptions:
        return_diagnostic = self._resolve_option(
            include_diagnostic,
            default=self._diagnostic_enabled,
        )
        export_enabled = self._resolve_option(
            export,
            default=self._result_exporter.config.enabled,
        )
        export_diagnostic = (
            export_enabled
            and self._result_exporter.config.diagnostics.enabled
        )

        return _AnalysisRunOptions(
            return_diagnostic=return_diagnostic,
            export_enabled=export_enabled,
            build_diagnostic=return_diagnostic or export_diagnostic,
        )

    def _analyze_image_for_run(
        self,
        image: ImageInput,
        *,
        options: _AnalysisRunOptions,
        export_session: ExportSession | None,
    ) -> ImageAnalysisResult:
        result = self._image_pipeline.run(
            image,
            include_diagnostic=options.build_diagnostic,
        )

        if export_session is not None:
            export_session.write(result)

        return result

    @staticmethod
    def _result_for_caller(
        result: ImageAnalysisResult,
        options: _AnalysisRunOptions,
    ) -> ImageAnalysisResult:
        if options.return_diagnostic or result.diagnostic is None:
            return result

        return replace(result, diagnostic=None)

    def _export_context(
        self,
        *,
        enabled: bool,
        run_id: str,
        source_type: str,
        source_path: Path | None,
        output_directory: str | Path | None,
    ) -> ExportSession | nullcontext[None]:
        if not enabled:
            return nullcontext()
        return self._result_exporter.open_session(
            run_id=run_id,
            source_type=source_type,
            source_path=source_path,
            root_directory=output_directory,
        )

    @staticmethod
    def _resolve_option(value: bool | None, *, default: bool) -> bool:
        return default if value is None else value

    @staticmethod
    def _single_result(
        results: Iterator[ImageAnalysisResult],
    ) -> ImageAnalysisResult:
        collected = tuple(results)
        if len(collected) != 1:
            raise RuntimeError(
                "Ожидался ровно один результат анализа изображения."
            )
        return collected[0]

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((perf_counter() - started_at) * 1000.0, 3)


@dataclass(frozen=True)
class _AnalysisRunOptions:
    return_diagnostic: bool
    export_enabled: bool
    build_diagnostic: bool


@dataclass
class _AnalysisRunStats:
    image_count: int = 0
    empty_image_count: int = 0
    cell_count: int = 0

    def add(self, result: ImageAnalysisResult) -> None:
        self.image_count += 1
        self.empty_image_count += int(result.is_empty)
        self.cell_count += result.cell_count
