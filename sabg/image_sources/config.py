from __future__ import annotations

from pydantic import Field, field_validator

from sabg.config.base import ConfigModel


class FolderImageSourceConfig(ConfigModel):
    """Настройки получения изображений из папки."""

    recursive: bool = Field(
        default=False,
        description=(
            "Искать изображения также во вложенных папках."
        ),
    )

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
        description=(
            "Расширения файлов, которые считаются изображениями."
        ),
    )

    @field_validator("allowed_extensions")
    @classmethod
    def normalize_extensions(
        cls,
        extensions: tuple[str, ...],
    ) -> tuple[str, ...]:
        normalized_extensions = tuple(
            extension.lower().strip()
            for extension in extensions
        )

        if any(
            not extension.startswith(".")
            for extension in normalized_extensions
        ):
            raise ValueError(
                "Каждое расширение должно начинаться с точки, "
                "например '.tif'."
            )

        if len(set(normalized_extensions)) != len(
            normalized_extensions
        ):
            raise ValueError(
                "allowed_extensions не должен содержать повторов."
            )

        return normalized_extensions