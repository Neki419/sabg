"""Анализ одного изображения и папки с общей моделью."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .background import find_backgrounds
from .batch import analyze_folder
from .config import Config, load_config
from .export import Run
from .metrics import calculate_cell_metrics, calculate_score_map
from .model import Model
from .segmentation import filter_predictions
from .structures import ImageResult


def load_image(source: str | Path | np.ndarray) -> np.ndarray:
    """Прочитать файл либо принять готовый RGB-массив без смены каналов."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3 or not source.size:
            raise ValueError("Нужен непустой RGB-массив uint8 размера H × W × 3")
        return np.ascontiguousarray(source)

    path = Path(source).expanduser()
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as error:
        raise ValueError(f"Не удалось прочитать изображение {path}") from error
    # Python открывает пути с Unicode на Windows. OpenCV получает только содержимое файла.
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Analyzer:
    """Модель загружается один раз. Для тестов можно передать свою модель с predict()."""

    def __init__(self, config: Config | str | Path | None = None, *, model=None):
        self.config = load_config(config)
        self.model = model if model is not None else Model(self.config.model)
        if isinstance(self.model, Model):
            self.config.model.device = self.model.device
        self._loaded_model_config = self.config.model.model_copy()
        self.model_info = {
            "class": type(self.model).__qualname__,
            "weights_sha256": getattr(self.model, "weights_sha256", None),
        }

    def _check_model(self) -> None:
        if self.config.model != self._loaded_model_config:
            raise ValueError("Для новых весов или устройства создайте новый Analyzer")

    def analyze_image(
        self, image: str | Path | np.ndarray, *, image_id: str | None = None
    ) -> ImageResult:
        """Получить маски и все измерения без визуализации и записи на диск."""
        self._check_model()
        path = None if isinstance(image, np.ndarray) else Path(image).expanduser().resolve()
        rgb = load_image(image)
        config = self.config.model_copy(deep=True)

        predictions = self.model.predict(rgb)
        rejected = {}
        cells = filter_predictions(predictions, config.segmentation, rejected=rejected)
        find_backgrounds(cells, config.background)
        score_map = calculate_score_map(rgb, config.metrics)
        calculate_cell_metrics(cells, score_map, config.metrics)

        return ImageResult(
            image_id=image_id or (path.name if path else "image"),
            image=rgb,
            cells=cells,
            score_map=score_map,
            config=config,
            rejected=rejected,
            model_info=self.model_info.copy(),
            source_path=path,
        )

    def analyze_folder(
        self,
        folder: str | Path,
        *,
        output: str | Path | None = None,
        recursive: bool | None = None,
        resume: bool = False,
        progress: bool | Callable[[int, int, str], None] = True,
        stop_requested: Callable[[], bool] | None = None,
    ) -> Run:
        """Новый запуск по умолчанию. Для продолжения указать output и resume=True."""
        self._check_model()
        return analyze_folder(
            self, folder, output=output, recursive=recursive, resume=resume, progress=progress,
            stop_requested=stop_requested,
        )
