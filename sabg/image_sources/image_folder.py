from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

from sabg.image_analysis import ImageInput
from sabg.observability.events import log_event

from .config import FolderImageSourceConfig
from .errors import (
    ImageFolderNotFoundError,
    NoImagesFoundError,
)
from .image_file import load_image_file


class FolderImageSource:
    """Последовательно читает изображения из папки."""

    def __init__(
        self,
        config: FolderImageSourceConfig,
    ) -> None:
        self._config = config

    def iter_images(
        self,
        folder: str | Path,
    ) -> Iterator[ImageInput]:
        folder_path = Path(folder)
        logger = logging.getLogger(__name__)

        if not folder_path.is_dir():
            log_event(
                logger,
                logging.ERROR,
                "image_source.folder.not_found",
                folder_path=folder_path,
            )
            raise ImageFolderNotFoundError(
                f"Папка изображений не найдена: {folder_path}."
            )

        image_paths = self._collect_image_paths(folder_path)

        if not image_paths:
            log_event(
                logger,
                logging.ERROR,
                "image_source.folder.empty",
                folder_path=folder_path,
                recursive=self._config.recursive,
                allowed_extensions=tuple(
                    self._config.allowed_extensions
                ),
            )
            raise NoImagesFoundError(
                f"В папке {folder_path} нет подходящих изображений."
            )

        log_event(
            logger,
            logging.INFO,
            "image_source.folder.scanned",
            folder_path=folder_path,
            image_count=len(image_paths),
            recursive=self._config.recursive,
            allowed_extensions=tuple(
                self._config.allowed_extensions
            ),
        )

        for image_path in image_paths:
            yield load_image_file(
                image_path,
                image_id=(
                    image_path
                    .relative_to(folder_path)
                    .as_posix()
                ),
            )

    def _collect_image_paths(
        self,
        folder: Path,
    ) -> tuple[Path, ...]:
        candidates = (
            folder.rglob("*")
            if self._config.recursive
            else folder.iterdir()
        )

        return tuple(
            sorted(
                path
                for path in candidates
                if (
                    path.is_file()
                    and path.suffix.lower()
                    in self._config.allowed_extensions
                )
            )
        )
