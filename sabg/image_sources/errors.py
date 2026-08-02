class ImageSourceError(RuntimeError):
    """Ошибка получения входного изображения."""


class ImageFolderNotFoundError(ImageSourceError):
    """Папка с изображениями не найдена."""


class NoImagesFoundError(ImageSourceError):
    """Источник не содержит поддерживаемых изображений."""


class ImageLoadingError(ImageSourceError):
    """Файл найден, но не может быть прочитан как изображение."""