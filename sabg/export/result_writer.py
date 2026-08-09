from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import TracebackType
from typing import IO

from sabg.image_analysis import ImageAnalysisResult

from .config import (
    ExistingFilePolicy,
    NumericalExportConfig,
    NumericalFormat,
)
from .errors import OutputFileAlreadyExistsError
from .serializers import (
    CELL_CSV_FIELDS,
    IMAGE_CSV_FIELDS,
    serialize_cell_row,
    serialize_image_row,
    serialize_result,
)


class NumericalResultWriter:
    """Потоково записывает численные результаты одного запуска."""

    def __init__(
        self,
        *,
        output_directory: Path,
        config: NumericalExportConfig,
        existing_file_policy: ExistingFilePolicy,
        run_id: str,
    ) -> None:
        self._directory = output_directory
        self._config = config
        self._existing_file_policy = existing_file_policy
        self._run_id = run_id
        self._json_file: IO[str] | None = None
        self._images_file: IO[str] | None = None
        self._cells_file: IO[str] | None = None
        self._images_writer: csv.DictWriter[str] | None = None
        self._cells_writer: csv.DictWriter[str] | None = None
        self._first_json_item = True
        self._temporary_paths: dict[Path, Path] = {}

    def __enter__(self) -> NumericalResultWriter:
        self._directory.mkdir(parents=True, exist_ok=True)
        targets = self.output_paths

        if self._existing_file_policy is ExistingFilePolicy.ERROR:
            for target in targets:
                if target.exists():
                    raise OutputFileAlreadyExistsError(target)

        if NumericalFormat.JSON in self._config.formats:
            target = self._directory / "results.json"
            temporary = self._temporary_path(target)
            self._json_file = temporary.open("w", encoding="utf-8")
            self._json_file.write('{"images":[')

        if NumericalFormat.CSV in self._config.formats:
            images_target = self._directory / "images.csv"
            cells_target = self._directory / "cells.csv"
            self._images_file = self._temporary_path(images_target).open(
                "w", encoding="utf-8", newline=""
            )
            self._cells_file = self._temporary_path(cells_target).open(
                "w", encoding="utf-8", newline=""
            )
            self._images_writer = csv.DictWriter(
                self._images_file,
                fieldnames=IMAGE_CSV_FIELDS,
            )
            self._cells_writer = csv.DictWriter(
                self._cells_file,
                fieldnames=CELL_CSV_FIELDS,
            )
            self._images_writer.writeheader()
            self._cells_writer.writeheader()

        return self

    def write(self, result: ImageAnalysisResult) -> None:
        if self._json_file is not None:
            if not self._first_json_item:
                self._json_file.write(",")
            json.dump(
                serialize_result(result),
                self._json_file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            self._first_json_item = False

        if self._images_writer is not None:
            self._images_writer.writerow(serialize_image_row(result))
        if self._cells_writer is not None:
            self._cells_writer.writerows(
                serialize_cell_row(result.image_id, cell)
                for cell in result.cells
            )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._json_file is not None and exc_type is None:
            self._json_file.write("]}")

        for file in (
            self._json_file,
            self._images_file,
            self._cells_file,
        ):
            if file is not None:
                file.close()

        if exc_type is None:
            for temporary, target in self._temporary_paths.items():
                os.replace(temporary, target)
        else:
            for temporary in self._temporary_paths:
                temporary.unlink(missing_ok=True)

    @property
    def output_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        if NumericalFormat.JSON in self._config.formats:
            paths.append(self._directory / "results.json")
        if NumericalFormat.CSV in self._config.formats:
            paths.extend(
                (
                    self._directory / "images.csv",
                    self._directory / "cells.csv",
                )
            )
        return tuple(paths)

    def _temporary_path(self, target: Path) -> Path:
        temporary = target.with_name(
            f".{target.name}.{self._run_id}.tmp"
        )
        self._temporary_paths[temporary] = target
        return temporary
