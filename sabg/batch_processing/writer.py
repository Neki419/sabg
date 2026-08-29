from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from sabg.export.config import DiagnosticImageFormat, ExistingFilePolicy
from sabg.export.errors import OutputFileAlreadyExistsError
from sabg.export.image_writer import write_rgb_image
from sabg.export.serializers import serialize_result
from sabg.image_analysis import ImageAnalysisResult, ImageDiagnostic

from .config import BatchProcessingConfig, DiagnosticsMode
from .models import ImageAnalysisTask, TaskStatus


class BatchResultWriter:
    """Пишет результат каждого изображения отдельной JSONL-строкой."""

    def __init__(
        self,
        *,
        output_directory: str | Path,
        config: BatchProcessingConfig,
        existing_file_policy: ExistingFilePolicy,
        diagnostic_image_format: DiagnosticImageFormat,
    ) -> None:
        self.output_directory = Path(output_directory)
        self._config = config
        self._existing_file_policy = existing_file_policy
        self._diagnostic_image_format = diagnostic_image_format
        self._results_file: IO[str] | None = None

    def __enter__(self) -> BatchResultWriter:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self._prepare_results_file()
        self._results_file = self.results_path.open(
            "a",
            encoding="utf-8",
        )
        return self

    def write_completed(
        self,
        *,
        task: ImageAnalysisTask,
        result: ImageAnalysisResult,
    ) -> None:
        diagnostic_paths = self._write_diagnostic(task, result)
        self._write_record(
            {
                "task": _serialize_task(task),
                "status": TaskStatus.COMPLETED.value,
                "result": serialize_result(result),
                "diagnostics": [
                    path.as_posix()
                    for path in diagnostic_paths
                ],
            }
        )

    def write_failed(
        self,
        *,
        task: ImageAnalysisTask,
        error: BaseException,
    ) -> None:
        self._write_record(
            {
                "task": _serialize_task(task),
                "status": TaskStatus.FAILED.value,
                "error": str(error),
            }
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._results_file is not None:
            self._results_file.close()

    @property
    def results_path(self) -> Path:
        return self.output_directory / self._config.results_filename

    def _prepare_results_file(self) -> None:
        results_path = self.results_path

        if not results_path.exists():
            return

        if self._config.skip_completed:
            return

        if self._existing_file_policy is ExistingFilePolicy.ERROR:
            raise OutputFileAlreadyExistsError(results_path)

        if self._existing_file_policy is ExistingFilePolicy.OVERWRITE:
            results_path.unlink()

    def load_completed_task_ids(self) -> set[str]:
        if not self.results_path.is_file():
            return set()

        completed: set[str] = set()
        with self.results_path.open("r", encoding="utf-8") as file:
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

    def _write_diagnostic(
        self,
        task: ImageAnalysisTask,
        result: ImageAnalysisResult,
    ) -> tuple[Path, ...]:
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
        extension = self._diagnostic_image_format.value

        diagnostic = result.diagnostic

        if self._config.diagnostics_mode is DiagnosticsMode.BOARD:
            path = directory / f"{stem}_diagnostic.{extension}"
            return (
                write_rgb_image(
                    diagnostic.board_rgb,
                    path,
                    existing_file_policy=self._existing_file_policy,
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
                existing_file_policy=self._existing_file_policy,
            )
            for suffix, image in images
        )

    def _write_record(self, record: dict[str, Any]) -> None:
        if self._results_file is None:
            raise RuntimeError("BatchResultWriter не открыт.")

        json.dump(
            record,
            self._results_file,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._results_file.write("\n")
        self._results_file.flush()


def _serialize_task(task: ImageAnalysisTask) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "image_path": task.image_path.as_posix(),
        "relative_path": task.relative_path.as_posix(),
        "group_id": task.group_id,
    }


def _safe_task_stem(task: ImageAnalysisTask) -> str:
    flattened = task.relative_path.with_suffix("").as_posix()
    safe = "".join(
        char
        if char.isalnum() or char in ("-", "_", ".")
        else "__"
        for char in flattened
    ).strip("._")
    return safe or "image"
