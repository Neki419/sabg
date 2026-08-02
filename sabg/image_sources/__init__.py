"""
Получение входных изображений из внешних источников.

Модуль преобразует файлы и папки в ImageInput,
не выполняя анализ изображений.
"""

from .errors import (
    ImageFolderNotFoundError,
    ImageLoadingError,
    ImageSourceError,
    NoImagesFoundError,
)
from .image_file import load_image_file
from .image_folder import FolderImageSource

__all__ = [
    "FolderImageSource",
    "ImageFolderNotFoundError",
    "ImageLoadingError",
    "ImageSourceError",
    "NoImagesFoundError",
    "load_image_file",
]