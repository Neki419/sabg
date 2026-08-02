from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .models import ImageInput


def prepare_model_input(image: ImageInput) -> Tensor:
    """
    Преобразует RGB uint8 [H, W, C]
    в float32 Tensor [C, H, W] диапазона [0, 1].
    """
    pixels = image.pixels_rgb

    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(
            "Ожидалось RGB-изображение формы [H, W, 3], "
            f"получено {pixels.shape}."
        )

    if pixels.dtype != np.uint8:
        raise ValueError(
            "Ожидалось изображение с dtype uint8, "
            f"получен {pixels.dtype}."
        )

    tensor = torch.from_numpy(
        np.ascontiguousarray(pixels)
    )

    return (
        tensor
        .permute(2, 0, 1)
        .to(dtype=torch.float32)
        .div(255.0)
    )