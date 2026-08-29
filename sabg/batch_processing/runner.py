from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sabg.image_analysis import ImageAnalysisPipeline
from sabg.image_io import load_image_file
from sabg.observability.context import logging_context
from sabg.observability.events import log_event

from .config import BatchProcessingConfig, DiagnosticsMode
from .folder_tasks import collect_folder_tasks
from .models import ImageAnalysisTask, ImageTaskOutcome, TaskStatus
from .writer import BatchResultWriter


class BatchAnalysisRunner:
    """
    Последовательно анализирует набор изображений.

    Runner отвечает за порядок выполнения: взять task, загрузить файл,
    вызвать ImageAnalysisPipeline, записать результат, вернуть outcome.
    """

    def __init__(
        self,
        *,
        image_pipeline: ImageAnalysisPipeline,
        config: BatchProcessingConfig,
    ) -> None:
        self._image_pipeline = image_pipeline
        self._config = config
        self._logger = logging.getLogger(__name__)

    def run_folder(
        self,
        root: str | Path,
        *,
        output_directory: str | Path | None = None,
        diagnostics_mode: DiagnosticsMode | None = None,
    ) -> Iterator[ImageTaskOutcome]:
        """Собирает задачи из папки и запускает их как один batch."""
        tasks = collect_folder_tasks(root, self._config)
        yield from self.run(
            tasks,
            output_directory=output_directory,
            diagnostics_mode=diagnostics_mode,
            source_path=Path(root),
        )

    def run(
        self,
        tasks: Iterable[ImageAnalysisTask],
        *,
        output_directory: str | Path | None = None,
        diagnostics_mode: DiagnosticsMode | None = None,
        source_path: Path | None = None,
    ) -> Iterator[ImageTaskOutcome]:
        """
        Выполняет готовый набор задач.

        Метод возвращает outcomes потоком, но сами тяжёлые данные
        сохраняются на диск через BatchResultWriter.
        """
        run_id = str(uuid4())
        task_list = tuple(tasks)
        output_path = self._resolve_output_directory(output_directory)
        mode = diagnostics_mode or self._config.diagnostics_mode
        started_at = perf_counter()

        with logging_context(
            run_id=run_id,
            source_type="batch",
            source_path=source_path,
        ):
            log_event(
                self._logger,
                logging.INFO,
                "batch.run.started",
                task_count=len(task_list),
                output_directory=output_path,
                diagnostics_mode=mode.value,
            )

            stats = _BatchRunStats()

            with self._open_writer(
                output_directory=output_path,
                diagnostics_mode=mode,
            ) as writer:
                completed_task_ids = self._load_completed_task_ids(writer)
                for task in task_list:
                    outcome = self._process_task(
                        task,
                        writer=writer,
                        diagnostics_mode=mode,
                        completed_task_ids=completed_task_ids,
                    )
                    stats.add(outcome)
                    yield outcome

            log_event(
                self._logger,
                logging.INFO,
                "batch.run.completed",
                duration_ms=_elapsed_ms(started_at),
                task_count=len(task_list),
                completed_count=stats.completed_count,
                failed_count=stats.failed_count,
                skipped_count=stats.skipped_count,
                output_directory=output_path,
            )

    def _resolve_output_directory(
        self,
        output_directory: str | Path | None,
    ) -> Path:
        """Возвращает явную папку вывода или дефолт из batch-конфига."""
        return Path(
            output_directory
            if output_directory is not None
            else self._config.output_directory
        )

    def _open_writer(
        self,
        *,
        output_directory: str | Path,
        diagnostics_mode: DiagnosticsMode,
    ) -> BatchResultWriter:
        """Создаёт writer с фактическим режимом диагностики для запуска."""
        writer_config = self._config.model_copy(
            update={"diagnostics_mode": diagnostics_mode}
        )

        return BatchResultWriter(
            output_directory=output_directory,
            config=writer_config,
        )

    def _load_completed_task_ids(
        self,
        writer: BatchResultWriter,
    ) -> set[str]:
        """Читает уже обработанные task_id для resume-режима."""
        if not self._config.skip_completed:
            return set()

        return writer.load_completed_task_ids()

    def _process_task(
        self,
        task: ImageAnalysisTask,
        *,
        writer: BatchResultWriter,
        diagnostics_mode: DiagnosticsMode,
        completed_task_ids: set[str],
    ) -> ImageTaskOutcome:
        """Пропускает completed-задачи или запускает анализ файла."""
        if task.task_id in completed_task_ids:
            return ImageTaskOutcome.skipped(task)

        return self._run_one(
            task,
            writer=writer,
            diagnostics_mode=diagnostics_mode,
        )

    def _run_one(
        self,
        task: ImageAnalysisTask,
        *,
        writer: BatchResultWriter,
        diagnostics_mode: DiagnosticsMode,
    ) -> ImageTaskOutcome:
        """Загружает, анализирует и записывает один файл изображения."""
        started_at = perf_counter()

        with logging_context(image_id=task.task_id):
            try:
                image = load_image_file(
                    task.image_path,
                    image_id=task.task_id,
                )
                result = self._image_pipeline.run(
                    image,
                    include_diagnostic=(
                        diagnostics_mode is not DiagnosticsMode.NONE
                    ),
                )
                duration_seconds = perf_counter() - started_at
                writer.write_completed(
                    task=task,
                    result=result,
                    duration_seconds=duration_seconds,
                )
                return ImageTaskOutcome.completed(
                    task,
                    duration_seconds=duration_seconds,
                )
            except Exception as error:
                duration_seconds = perf_counter() - started_at
                writer.write_failed(
                    task=task,
                    error=error,
                    duration_seconds=duration_seconds,
                )

                if not self._config.continue_on_error:
                    raise

                log_event(
                    self._logger,
                    logging.ERROR,
                    "batch.task.failed",
                    task_id=task.task_id,
                    image_path=task.image_path,
                    exc_info=True,
                )

                return ImageTaskOutcome.failed(
                    task,
                    duration_seconds=duration_seconds,
                    error=error,
                )


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000.0, 3)


@dataclass
class _BatchRunStats:
    """Счётчики для итогового лога batch-запуска."""

    completed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0

    def add(self, outcome: ImageTaskOutcome) -> None:
        if outcome.status is TaskStatus.COMPLETED:
            self.completed_count += 1
        elif outcome.status is TaskStatus.FAILED:
            self.failed_count += 1
        elif outcome.status is TaskStatus.SKIPPED:
            self.skipped_count += 1
