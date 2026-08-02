from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from .config import PixelScoreConfig
from .models import PixelScoreMap

RGBImage = npt.NDArray[np.uint8]


class PixelScoreCalculator:
    """Строит карту сине-зелёного сигнала RGB-изображения."""

    def __init__(self, config: PixelScoreConfig) -> None:
        self._config = config

    def calculate(self, image_rgb: RGBImage) -> PixelScoreMap:
        _validate_rgb_image(image_rgb)

        image_float = image_rgb.astype(np.float32) / 255.0

        hsv = cv2.cvtColor(
            image_float,
            cv2.COLOR_RGB2HSV,
        )

        hue = hsv[..., 0]
        saturation = hsv[..., 1]
        value = hsv[..., 2]

        hue_score = self._calculate_hue_score(hue)

        saturation_score = _linear_score(
            saturation,
            minimum=self._config.saturation_minimum,
            full_score=self._config.saturation_full_score,
        )

        value_score = _linear_score(
            value,
            minimum=self._config.value_minimum,
            full_score=self._config.value_full_score,
        )

        pixel_score = (
            hue_score
            * saturation_score
            * value_score
        )

        return PixelScoreMap(
            values=np.clip(
                pixel_score,
                0.0,
                1.0,
            ).astype(np.float32, copy=False),
        )

    def _calculate_hue_score(
        self,
        hue: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        hue_min = self._config.hue_min_deg
        hue_max = self._config.hue_max_deg
        margin = self._config.hue_transition_margin_deg

        score = np.zeros_like(hue, dtype=np.float32)

        main_range = (
            (hue >= hue_min)
            & (hue <= hue_max)
        )
        score[main_range] = 1.0

        if margin == 0.0:
            return score

        left_transition = (
            (hue >= hue_min - margin)
            & (hue < hue_min)
        )
        score[left_transition] = (
            hue[left_transition]
            - (hue_min - margin)
        ) / margin

        right_transition = (
            (hue > hue_max)
            & (hue <= hue_max + margin)
        )
        score[right_transition] = (
            hue_max
            + margin
            - hue[right_transition]
        ) / margin

        return score


def _linear_score(
    values: npt.NDArray[np.float32],
    *,
    minimum: float,
    full_score: float,
) -> npt.NDArray[np.float32]:
    score = (
        (values - minimum)
        / (full_score - minimum)
    )

    return np.clip(
        score,
        0.0,
        1.0,
    ).astype(np.float32, copy=False)


def _validate_rgb_image(image_rgb: RGBImage) -> None:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            "Ожидалось RGB-изображение формы [H, W, 3], "
            f"получено {image_rgb.shape}."
        )

    if image_rgb.dtype != np.uint8:
        raise ValueError(
            "Ожидалось RGB-изображение с dtype uint8, "
            f"получен {image_rgb.dtype}."
        )