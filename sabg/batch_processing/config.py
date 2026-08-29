from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, field_validator

from sabg.config.base import ConfigModel
from sabg.export.config import DiagnosticImageFormat, ExistingFilePolicy


class DiagnosticsMode(StrEnum):
    """Сколько диагностических изображений сохранять для каждой картинки."""

    # Диагностика не строится и не сохраняется. Самый быстрый режим.
    NONE = "none"

    # Сохраняется только итоговая доска 2x2. Удобно для массовой проверки.
    BOARD = "board"

    # Сохраняется доска и все отдельные панели диагностики.
    FULL = "full"


class BatchResultFormat(StrEnum):
    """Формат численных результатов batch-запуска."""

    # Надёжный потоковый формат: одна JSON-строка на одно изображение.
    JSONL = "jsonl"

    # Табличный формат для Excel/R/pandas: images.csv, cells.csv, tasks.csv.
    CSV = "csv"


class BatchProcessingConfig(ConfigModel):
    """
    Настройки последовательного запуска по папке изображений.

    Первая версия batch-обработки намеренно обрабатывает изображения
    по одному: загрузка -> анализ -> запись -> следующая картинка.
    """

    # Искать изображения во всех вложенных папках, а не только в корне.
    recursive: bool = True

    # Файлы с другими расширениями не попадают в список задач.
    allowed_extensions: tuple[str, ...] = Field(
        default=(
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
            ".bmp",
        ),
        min_length=1,
    )

    # Если одно изображение упало, записать failed и перейти к следующему.
    continue_on_error: bool = True

    # При повторном запуске пропускать task_id, уже записанные как completed.
    skip_completed: bool = True

    # Что делать, если выходной файл/диагностика уже существует.
    existing_file_policy: ExistingFilePolicy = ExistingFilePolicy.ERROR

    # Куда писать результаты, если output_directory не передан в запуск.
    output_directory: Path = Path("output")

    # Можно выбрать jsonl, csv или оба формата сразу.
    output_formats: tuple[BatchResultFormat, ...] = Field(
        default=(
            BatchResultFormat.JSONL,
            BatchResultFormat.CSV,
        ),
        min_length=1,
    )

    # Управляет построением и записью диагностических изображений.
    diagnostics_mode: DiagnosticsMode = DiagnosticsMode.NONE

    # Формат файлов диагностики: png удобен, tiff иногда нужен для качества.
    diagnostic_image_format: DiagnosticImageFormat = DiagnosticImageFormat.PNG

    # Основной результат batch-запуска. Одна JSON-строка на изображение.
    results_jsonl_filename: str = "results.jsonl"

    # CSV со статусом каждой задачи: completed, failed или skipped.
    tasks_csv_filename: str = "tasks.csv"

    # CSV со строкой на каждое успешно обработанное изображение.
    images_csv_filename: str = "images.csv"

    # CSV со строкой на каждую найденную клетку.
    cells_csv_filename: str = "cells.csv"

    # Подпапка внутри output_directory для диагностических изображений.
    diagnostics_directory_name: str = "diagnostics"

    @field_validator("allowed_extensions")
    @classmethod
    def normalize_extensions(
        cls,
        extensions: tuple[str, ...],
    ) -> tuple[str, ...]:
        normalized = tuple(
            extension.lower().strip()
            for extension in extensions
        )

        if any(not extension.startswith(".") for extension in normalized):
            raise ValueError(
                "Каждое расширение должно начинаться с точки, "
                "например '.tif'."
            )

        if len(set(normalized)) != len(normalized):
            raise ValueError(
                "allowed_extensions не должен содержать повторов."
            )

        return normalized

    @field_validator("output_formats")
    @classmethod
    def validate_output_formats(
        cls,
        formats: tuple[BatchResultFormat, ...],
    ) -> tuple[BatchResultFormat, ...]:
        if len(set(formats)) != len(formats):
            raise ValueError(
                "output_formats не должен содержать повторов."
            )

        return formats
