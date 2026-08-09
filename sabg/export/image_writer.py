from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import ExistingFilePolicy
from .errors import ImageWritingError, OutputFileAlreadyExistsError


def write_rgb_image(
    image_rgb: np.ndarray,
    path: str | Path,
    *,
    existing_file_policy: ExistingFilePolicy,
) -> Path:
    _validate_rgb_image(image_rgb)
    output_path = Path(path)

    if (
        output_path.exists()
        and existing_file_policy is ExistingFilePolicy.ERROR
    ):
        raise OutputFileAlreadyExistsError(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if not cv2.imwrite(str(output_path), image_bgr):
        raise ImageWritingError(output_path)

    return output_path


def _validate_rgb_image(image_rgb: np.ndarray) -> None:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            "Ожидалось RGB-изображение формы [H, W, 3], "
            f"получено {image_rgb.shape}."
        )
    if image_rgb.dtype != np.uint8:
        raise ValueError(
            "Ожидалось изображение с dtype uint8, "
            f"получен {image_rgb.dtype}."
        )
