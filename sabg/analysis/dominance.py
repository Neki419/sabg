from __future__ import annotations

import numpy as np

from .config import DominanceConfig
from .models import BinaryMask, PixelScoreMap, RegionDominance


class DominanceCalculator:
    """Рассчитывает доминирование внутри маски клетки или фона."""

    def __init__(self, config: DominanceConfig) -> None:
        self._config = config

    def calculate_region(
        self,
        score_map: PixelScoreMap,
        mask: BinaryMask,
    ) -> RegionDominance:
        _validate_mask(score_map, mask)

        scores = score_map.values[mask]
        total_pixel_count = int(scores.size)

        if total_pixel_count == 0:
            raise ValueError(
                "Невозможно рассчитать доминирование "
                "для пустой маски."
            )

        positive_scores = scores[
            scores >= self._config.positive_pixel_threshold
        ]

        positive_pixel_count = int(positive_scores.size)

        positive_area_fraction = (
            positive_pixel_count / total_pixel_count
        )

        mean_positive_score = (
            float(np.mean(positive_scores, dtype=np.float64))
            if positive_pixel_count > 0
            else 0.0
        )

        dominance = (
            positive_area_fraction
            * mean_positive_score
        )

        return RegionDominance(
            total_pixel_count=total_pixel_count,
            positive_pixel_count=positive_pixel_count,
            positive_area_fraction=positive_area_fraction,
            mean_positive_score=mean_positive_score,
            dominance=dominance,
        )

    def calculate_relative(
        self,
        *,
        cell_dominance: float,
        background_dominance: float,
    ) -> tuple[float, float]:
        absolute_excess = max(
            0.0,
            cell_dominance - background_dominance,
        )

        relative_dominance = (
            absolute_excess
            / (
                1.0
                - background_dominance
                + self._config.normalization_epsilon
            )
        )

        return (
            absolute_excess,
            float(np.clip(relative_dominance, 0.0, 1.0)),
        )


def _validate_mask(
    score_map: PixelScoreMap,
    mask: BinaryMask,
) -> None:
    if mask.dtype != np.bool_:
        raise ValueError(
            f"Ожидалась bool-маска, получен {mask.dtype}."
        )

    if mask.shape != score_map.image_shape:
        raise ValueError(
            "Форма маски должна совпадать с формой PixelScoreMap: "
            f"{mask.shape} != {score_map.image_shape}."
        )