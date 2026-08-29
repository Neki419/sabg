from __future__ import annotations

import csv
import json
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from sabg.export.config import ExistingFilePolicy
from sabg.export.errors import OutputFileAlreadyExistsError
from sabg.export.image_writer import write_rgb_image
from sabg.export.serializers import (
    CELL_CSV_FIELDS,
    IMAGE_CSV_FIELDS,
    serialize_cell_row,
    serialize_image_row,
    serialize_result,
)
from sabg.image_analysis import ImageAnalysisResult, ImageDiagnostic

from .config import (
    BatchProcessingConfig,
    BatchResultFormat,
    DiagnosticsMode,
)
from .models import ImageAnalysisTask, TaskStatus

TASK_CSV_FIELDS = (
    "task_id",
    "status",
    "image_path",
    "relative_path",
    "group_id",
    "duration_seconds",
    "error",
)


class BatchResultWriter:
    """
    Пишет результат каждого изображения отдельной JSONL-строкой.

    JSONL выбран как основной формат batch-запуска: после каждой картинки
    появляется отдельная строка, поэтому частичный результат не теряется.
    """

    def __init__(
        self,
        *,
        output_directory: str | Path,
        config: BatchProcessingConfig,
    ) -> None:
        self.output_directory = Path(output_directory)
        self._config = config
        self._jsonl_file: IO[str] | None = None
        self._tasks_file: IO[str] | None = None
        self._images_file: IO[str] | None = None
        self._cells_file: IO[str] | None = None
        self._tasks_writer: csv.DictWriter[str] | None = None
        self._images_writer: csv.DictWriter[str] | None = None
        self._cells_writer: csv.DictWriter[str] | None = None

    def __enter__(self) -> BatchResultWriter:
        """Готовит output_directory и открывает выбранные форматы."""
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self._prepare_output_files()
        self._open_jsonl_file()
        self._open_csv_files()
        return self

    def write_completed(
        self,
        *,
        task: ImageAnalysisTask,
        result: ImageAnalysisResult,
        duration_seconds: float,
    ) -> None:
        """Записывает успешный результат и пути к диагностике."""
        diagnostic_paths = self._write_diagnostic(task, result)
        self._write_jsonl_record(
            task=task,
            status=TaskStatus.COMPLETED,
            duration_seconds=duration_seconds,
            result=result,
            diagnostic_paths=diagnostic_paths,
        )
        self._write_csv_rows(
            task=task,
            status=TaskStatus.COMPLETED,
            duration_seconds=duration_seconds,
            result=result,
        )

    def write_failed(
        self,
        *,
        task: ImageAnalysisTask,
        error: BaseException,
        duration_seconds: float,
    ) -> None:
        """Фиксирует ошибку по конкретной картинке в выбранных форматах."""
        self._write_jsonl_record(
            task=task,
            status=TaskStatus.FAILED,
            duration_seconds=duration_seconds,
            error=str(error),
        )
        self._write_csv_rows(
            task=task,
            status=TaskStatus.FAILED,
            duration_seconds=duration_seconds,
            error=str(error),
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        for file in (
            self._jsonl_file,
            self._tasks_file,
            self._images_file,
            self._cells_file,
        ):
            if file is not None:
                file.close()

    @property
    def jsonl_path(self) -> Path:
        return self.output_directory / self._config.results_jsonl_filename

    @property
    def tasks_csv_path(self) -> Path:
        return self.output_directory / self._config.tasks_csv_filename

    @property
    def images_csv_path(self) -> Path:
        return self.output_directory / self._config.images_csv_filename

    @property
    def cells_csv_path(self) -> Path:
        return self.output_directory / self._config.cells_csv_filename

    def _prepare_output_files(self) -> None:
        """
        Применяет existing_file_policy к выбранным выходным файлам.

        Если включён skip_completed, существующий файл нужен для resume,
        поэтому он остаётся на месте и открывается на дописывание.
        """
        for path in self._output_paths():
            self._prepare_output_file(path)

    def _prepare_output_file(self, path: Path) -> None:
        if not path.exists():
            return

        if self._config.skip_completed:
            return

        if self._config.existing_file_policy is ExistingFilePolicy.ERROR:
            raise OutputFileAlreadyExistsError(path)

        if self._config.existing_file_policy is ExistingFilePolicy.OVERWRITE:
            path.unlink()

    def load_completed_task_ids(self) -> set[str]:
        """Возвращает task_id, которые уже завершились успешно."""
        if self.jsonl_path.is_file():
            return self._load_completed_task_ids_from_jsonl()

        if self.tasks_csv_path.is_file():
            return self._load_completed_task_ids_from_csv()

        return set()

    def _load_completed_task_ids_from_jsonl(self) -> set[str]:
        completed: set[str] = set()
        with self.jsonl_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)
                task = record.get("task", {})
                if record.get("status") == TaskStatus.COMPLETED.value:
                    task_id = task.get("task_id")
                    if isinstance(task_id, str):
                        completed.add(task_id)
        return completed

    def _load_completed_task_ids_from_csv(self) -> set[str]:
        if not self.tasks_csv_path.is_file():
            return set()

        completed: set[str] = set()
        with self.tasks_csv_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            reader = csv.DictReader(file)
            for row in reader:
                if row.get("status") == TaskStatus.COMPLETED.value:
                    task_id = row.get("task_id")
                    if task_id:
                        completed.add(task_id)
        return completed

    def _write_diagnostic(
        self,
        task: ImageAnalysisTask,
        result: ImageAnalysisResult,
    ) -> tuple[Path, ...]:
        """Сохраняет диагностику согласно DiagnosticsMode."""
        if self._config.diagnostics_mode is DiagnosticsMode.NONE:
            return ()

        if result.diagnostic is None:
            raise ValueError(
                "Для записи диагностики результат должен содержать "
                "ImageDiagnostic."
            )

        directory = (
            self.output_directory
            / self._config.diagnostics_directory_name
        )
        stem = _safe_task_stem(task)
        extension = self._config.diagnostic_image_format.value

        diagnostic = result.diagnostic

        if self._config.diagnostics_mode is DiagnosticsMode.BOARD:
            path = directory / f"{stem}_diagnostic.{extension}"
            return (
                write_rgb_image(
                    diagnostic.board_rgb,
                    path,
                    existing_file_policy=(
                        self._config.existing_file_policy
                    ),
                ),
            )

        return self._write_full_diagnostic(
            diagnostic=diagnostic,
            directory=directory,
            stem=stem,
            extension=extension,
        )

    def _write_full_diagnostic(
        self,
        *,
        diagnostic: ImageDiagnostic,
        directory: Path,
        stem: str,
        extension: str,
    ) -> tuple[Path, ...]:
        """Сохраняет board и каждую отдельную диагностическую панель."""
        images = (
            ("diagnostic", diagnostic.board_rgb),
            ("detection", diagnostic.detection_overlay_rgb),
            ("regions", diagnostic.analysis_regions_rgb),
            ("pixel_score", diagnostic.pixel_score_rgb),
            ("relative", diagnostic.relative_dominance_rgb),
        )

        return tuple(
            write_rgb_image(
                image,
                directory / f"{stem}_{suffix}.{extension}",
                existing_file_policy=self._config.existing_file_policy,
            )
            for suffix, image in images
        )

    def _open_jsonl_file(self) -> None:
        if BatchResultFormat.JSONL not in self._config.output_formats:
            return

        self._jsonl_file = self.jsonl_path.open(
            "a",
            encoding="utf-8",
        )

    def _open_csv_files(self) -> None:
        if BatchResultFormat.CSV not in self._config.output_formats:
            return

        write_header = not self.tasks_csv_path.exists()
        self._tasks_file = self.tasks_csv_path.open(
            "a",
            encoding="utf-8",
            newline="",
        )
        self._tasks_writer = csv.DictWriter(
            self._tasks_file,
            fieldnames=TASK_CSV_FIELDS,
        )
        if write_header:
            self._tasks_writer.writeheader()

        self._images_file, self._images_writer = _open_csv_writer(
            self.images_csv_path,
            IMAGE_CSV_FIELDS,
        )
        self._cells_file, self._cells_writer = _open_csv_writer(
            self.cells_csv_path,
            CELL_CSV_FIELDS,
        )

    def _write_jsonl_record(
        self,
        *,
        task: ImageAnalysisTask,
        status: TaskStatus,
        duration_seconds: float,
        result: ImageAnalysisResult | None = None,
        diagnostic_paths: tuple[Path, ...] = (),
        error: str | None = None,
    ) -> None:
        """Записывает одну JSONL-строку и сразу сбрасывает её на диск."""
        if self._jsonl_file is None:
            return

        record: dict[str, Any] = {
            "task": _serialize_task(task),
            "status": status.value,
            "duration_seconds": duration_seconds,
        }

        if result is not None:
            record["result"] = serialize_result(result)
            record["diagnostics"] = [
                path.as_posix()
                for path in diagnostic_paths
            ]

        if error is not None:
            record["error"] = error

        json.dump(
            record,
            self._jsonl_file,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._jsonl_file.write("\n")
        self._jsonl_file.flush()

    def _write_csv_rows(
        self,
        *,
        task: ImageAnalysisTask,
        status: TaskStatus,
        duration_seconds: float,
        result: ImageAnalysisResult | None = None,
        error: str | None = None,
    ) -> None:
        """
        Пишет task/image/cell строки, если включён CSV-вывод.

        Skipped-задачи сюда не попадают: при resume они уже записаны
        раньше как completed, и повторная строка только засорила бы вывод.
        """
        if self._tasks_writer is None:
            return

        self._tasks_writer.writerow(
            {
                **_serialize_task(task),
                "status": status.value,
                "duration_seconds": duration_seconds,
                "error": error,
            }
        )

        if result is not None and self._images_writer is not None:
            self._images_writer.writerow(serialize_image_row(result))

        if result is not None and self._cells_writer is not None:
            self._cells_writer.writerows(
                serialize_cell_row(result.image_id, cell)
                for cell in result.cells
            )

        for file in (
            self._tasks_file,
            self._images_file,
            self._cells_file,
        ):
            if file is not None:
                file.flush()

    def _output_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []

        if BatchResultFormat.JSONL in self._config.output_formats:
            paths.append(self.jsonl_path)

        if BatchResultFormat.CSV in self._config.output_formats:
            paths.extend(
                (
                    self.tasks_csv_path,
                    self.images_csv_path,
                    self.cells_csv_path,
                )
            )

        return tuple(paths)


def _serialize_task(task: ImageAnalysisTask) -> dict[str, Any]:
    """Превращает task в JSON-совместимый словарь."""
    return {
        "task_id": task.task_id,
        "image_path": task.image_path.as_posix(),
        "relative_path": task.relative_path.as_posix(),
        "group_id": task.group_id,
    }


def _safe_task_stem(task: ImageAnalysisTask) -> str:
    """Строит безопасную основу имени файла из relative_path."""
    flattened = task.relative_path.with_suffix("").as_posix()
    safe = "".join(
        char
        if char.isalnum() or char in ("-", "_", ".")
        else "__"
        for char in flattened
    ).strip("._")
    return safe or "image"


def _open_csv_writer(
    path: Path,
    fieldnames: tuple[str, ...],
) -> tuple[IO[str], csv.DictWriter[str]]:
    write_header = not path.exists()
    file = path.open(
        "a",
        encoding="utf-8",
        newline="",
    )
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    return file, writer
