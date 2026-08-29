from __future__ import annotations

from pathlib import Path

from .config import BatchProcessingConfig
from .models import ImageAnalysisTask


class ImageFolderNotFoundError(RuntimeError):
    """Папка с изображениями не найдена."""


class NoImagesFoundError(RuntimeError):
    """Папка не содержит поддерживаемых изображений."""


def collect_folder_tasks(
    root: str | Path,
    config: BatchProcessingConfig,
) -> tuple[ImageAnalysisTask, ...]:
    """Собирает задания из папки и её подпапок."""
    root_path = Path(root)

    if not root_path.is_dir():
        raise ImageFolderNotFoundError(
            f"Папка изображений не найдена: {root_path}."
        )

    candidates = (
        root_path.rglob("*")
        if config.recursive
        else root_path.iterdir()
    )

    image_paths = tuple(
        sorted(
            path
            for path in candidates
            if (
                path.is_file()
                and path.suffix.lower()
                in config.allowed_extensions
            )
        )
    )

    if not image_paths:
        raise NoImagesFoundError(
            f"В папке {root_path} нет подходящих изображений."
        )

    return tuple(
        _build_task(
            image_path=image_path,
            root_path=root_path,
        )
        for image_path in image_paths
    )


def _build_task(
    *,
    image_path: Path,
    root_path: Path,
) -> ImageAnalysisTask:
    relative_path = image_path.relative_to(root_path)
    group_id = (
        relative_path.parts[0]
        if len(relative_path.parts) > 1
        else None
    )

    return ImageAnalysisTask(
        task_id=relative_path.as_posix(),
        image_path=image_path,
        relative_path=relative_path,
        group_id=group_id,
    )
