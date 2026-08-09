from __future__ import annotations

from pathlib import Path


class ExportError(RuntimeError):
    """Базовая ошибка экспорта."""


class OutputFileAlreadyExistsError(ExportError):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Выходной файл уже существует: {path}.")


class ImageWritingError(ExportError):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Не удалось сохранить изображение: {path}.")
