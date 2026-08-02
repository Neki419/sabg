from __future__ import annotations

from pathlib import Path


class ConfigLoadingError(RuntimeError):
    """Ошибка чтения или разбора конфигурационного файла."""

    def __init__(
        self,
        message: str,
        *,
        config_path: Path,
    ) -> None:
        self.config_path = config_path
        super().__init__(message)