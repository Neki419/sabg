from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator

from sabg.config.base import ConfigModel


class DiagnosticsMode(StrEnum):
    NONE = "none"
    BOARD = "board"
    FULL = "full"


class BatchProcessingConfig(ConfigModel):
    """Настройки последовательного запуска по папке изображений."""

    recursive: bool = True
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
    continue_on_error: bool = True
    skip_completed: bool = True
    diagnostics_mode: DiagnosticsMode = DiagnosticsMode.NONE
    results_filename: str = "results.jsonl"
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
