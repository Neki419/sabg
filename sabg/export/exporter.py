from __future__ import annotations

import re
from pathlib import Path
from types import TracebackType

from sabg.image_analysis import ImageAnalysisResult

from .config import ExportConfig
from .diagnostic_writer import DiagnosticWriter
from .result_writer import NumericalResultWriter


class ExportSession:
    """Экспортирует результаты одного запуска в общую директорию."""

    def __init__(
        self,
        *,
        config: ExportConfig,
        output_directory: Path,
        run_id: str,
    ) -> None:
        self.output_directory = output_directory
        self._config = config
        self._numerical_writer = NumericalResultWriter(
            output_directory=output_directory,
            config=config.numerical,
            existing_file_policy=config.existing_file_policy,
            run_id=run_id,
        )
        self._diagnostic_writer = DiagnosticWriter(
            config.diagnostics,
            existing_file_policy=config.existing_file_policy,
        )
        self.diagnostic_paths: list[Path] = []

    def __enter__(self) -> ExportSession:
        self._numerical_writer.__enter__()
        return self

    def write(self, result: ImageAnalysisResult) -> None:
        self._numerical_writer.write(result)
        if self._config.diagnostics.enabled:
            if result.diagnostic is None:
                raise ValueError(
                    "Для экспорта диагностики результат должен "
                    "содержать ImageDiagnostic."
                )
            self.diagnostic_paths.extend(
                self._diagnostic_writer.write(
                    image_id=result.image_id,
                    diagnostic=result.diagnostic,
                    output_directory=(
                        self.output_directory / "diagnostics"
                    ),
                )
            )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._numerical_writer.__exit__(
            exc_type,
            exc_value,
            traceback,
        )

    @property
    def numerical_paths(self) -> tuple[Path, ...]:
        return self._numerical_writer.output_paths


class ResultExporter:
    def __init__(self, config: ExportConfig) -> None:
        self.config = config

    def open_session(
        self,
        *,
        run_id: str,
        source_type: str,
        source_path: Path | None,
        root_directory: str | Path | None = None,
    ) -> ExportSession:
        root = Path(root_directory or self.config.root_directory)
        output_directory = root

        if self.config.group_by_source_folder:
            output_directory /= _source_directory_name(
                run_id=run_id,
                source_type=source_type,
                source_path=source_path,
            )

        return ExportSession(
            config=self.config,
            output_directory=output_directory,
            run_id=run_id,
        )


def _source_directory_name(
    *,
    run_id: str,
    source_type: str,
    source_path: Path | None,
) -> str:
    if source_path is None:
        candidate = f"run-{run_id}"
    elif source_type == "folder":
        candidate = source_path.name
    elif source_type == "file":
        candidate = source_path.parent.name or source_path.stem
    else:
        candidate = source_path.name

    safe_name = re.sub(r"[^\w.-]+", "_", candidate).strip("._")
    return safe_name or f"run-{run_id}"
