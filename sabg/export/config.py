from __future__ import annotations

from enum import StrEnum


class ExistingFilePolicy(StrEnum):
    """Поведение при конфликте с уже существующим выходным файлом."""

    ERROR = "error"
    OVERWRITE = "overwrite"


class DiagnosticImageFormat(StrEnum):
    """Формат файлов диагностических изображений."""

    PNG = "png"
    TIFF = "tiff"
