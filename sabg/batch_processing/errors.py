from __future__ import annotations


class BatchProcessingError(RuntimeError):
    """Базовая ошибка массовой обработки изображений."""


class ImageFolderNotFoundError(BatchProcessingError):
    """Папка с изображениями не найдена."""


class NoImagesFoundError(BatchProcessingError):
    """Папка не содержит поддерживаемых изображений."""
