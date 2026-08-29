from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from sabg.image_analysis import ImageInput
from sabg.observability.events import log_event

from .errors import ImageLoadingError


def load_image_file(
    path: str | Path,
    *,
    image_id: str | None = None,
) -> ImageInput:
    """
    Загружает файл как RGB uint8 ImageInput.

    OpenCV читает цветные изображения как BGR, поэтому перед анализом
    каналы явно переводятся в RGB.
    """
    image_path = Path(path)
    logger = logging.getLogger(__name__)

    image_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        log_event(
            logger,
            logging.ERROR,
            "image_io.file.loading_failed",
            image_path=image_path,
        )
        raise ImageLoadingError(
            f"Не удалось загрузить изображение: {image_path}."
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    image = ImageInput(
        # image_id нужен для связи результата с задачей и именами файлов.
        image_id=image_id or image_path.name,
        pixels_rgb=np.ascontiguousarray(image_rgb),
    )

    log_event(
        logger,
        logging.DEBUG,
        "image_io.file.loaded",
        image_path=image_path,
        image_id=image.image_id,
        width_px=image.width_px,
        height_px=image.height_px,
    )

    return image
