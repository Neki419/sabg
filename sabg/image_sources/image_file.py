from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from sabg.image_analysis import ImageInput

from .errors import ImageLoadingError


def load_image_file(
    path: str | Path,
    *,
    image_id: str | None = None,
) -> ImageInput:
    """Загружает файл как RGB uint8 ImageInput."""
    image_path = Path(path)

    image_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        raise ImageLoadingError(
            f"Не удалось загрузить изображение: {image_path}."
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return ImageInput(
        image_id=image_id or image_path.name,
        pixels_rgb=np.ascontiguousarray(image_rgb),
    )