from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .config import BatchProcessingConfig
from .errors import ImageFolderNotFoundError, NoImagesFoundError
from .models import ImageAnalysisTask


def collect_folder_tasks(
    root: str | Path,
    config: BatchProcessingConfig,
) -> tuple[ImageAnalysisTask, ...]:
    """
    Собирает задания из папки и её подпапок.

    Для текущего сценария проекта список задач можно держать в памяти:
    это только пути к файлам, не сами изображения.
    """
    root_path = Path(root)

    if not root_path.is_dir():
        raise ImageFolderNotFoundError(
            f"Папка изображений не найдена: {root_path}."
        )

    image_paths = tuple(
        sorted(
            _iter_image_paths(root_path, config)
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


def _iter_image_paths(
    root: Path,
    config: BatchProcessingConfig,
) -> Iterator[Path]:
    """Возвращает только файлы с разрешёнными расширениями."""
    candidates = (
        root.rglob("*")
        if config.recursive
        else root.iterdir()
    )

    for path in candidates:
        if (
            path.is_file()
            and path.suffix.lower()
            in config.allowed_extensions
        ):
            yield path


def _build_task(
    *,
    image_path: Path,
    root_path: Path,
) -> ImageAnalysisTask:
    """Создаёт стабильное задание из найденного файла."""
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
