from __future__ import annotations

from pydantic import Field, model_validator
from typing_extensions import Self

from sabg.config.base import ConfigModel


class PixelScoreConfig(ConfigModel):
    """Настройки расчёта сине-зелёного сигнала пикселя."""

    hue_min_deg: float = Field(
        default=100.0,
        ge=0.0,
        le=360.0,
        description=(
            "Нижняя граница основного диапазона "
            "сине-зелёных оттенков."
        ),
    )

    hue_max_deg: float = Field(
        default=240.0,
        ge=0.0,
        le=360.0,
        description=(
            "Верхняя граница основного диапазона "
            "сине-зелёных оттенков."
        ),
    )

    hue_transition_margin_deg: float = Field(
        default=25.0,
        ge=0.0,
        le=180.0,
        description=(
            "Ширина плавного перехода HueScore "
            "за границами основного диапазона."
        ),
    )

    saturation_minimum: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "Насыщенность, ниже которой SatScore равен нулю."
        ),
    )

    saturation_full_score: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description=(
            "Насыщенность, начиная с которой SatScore равен единице."
        ),
    )

    value_minimum: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description=(
            "Яркость, ниже которой ValScore равен нулю."
        ),
    )

    value_full_score: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description=(
            "Яркость, начиная с которой ValScore равен единице."
        ),
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        if self.hue_min_deg >= self.hue_max_deg:
            raise ValueError(
                "hue_min_deg должен быть меньше hue_max_deg."
            )

        if (
            self.hue_min_deg - self.hue_transition_margin_deg < 0.0
            or self.hue_max_deg + self.hue_transition_margin_deg > 360.0
        ):
            raise ValueError(
                "Диапазон Hue вместе с переходными областями "
                "должен находиться внутри диапазона [0, 360]."
            )

        if self.saturation_minimum >= self.saturation_full_score:
            raise ValueError(
                "saturation_minimum должен быть меньше "
                "saturation_full_score."
            )

        if self.value_minimum >= self.value_full_score:
            raise ValueError(
                "value_minimum должен быть меньше value_full_score."
            )

        return self


class DominanceConfig(ConfigModel):
    """Настройки расчёта доминирования в клетке и фоне."""

    positive_pixel_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Минимальный PixelScore пикселя, который считается "
            "сине-зелёным и вносит вклад в доминирование."
        ),
    )

    normalization_epsilon: float = Field(
        default=1.0e-6,
        gt=0.0,
        description=(
            "Малая величина для численно устойчивой "
            "фоновой нормализации."
        ),
    )


class CellColorAnalysisConfig(ConfigModel):
    pixel_score: PixelScoreConfig = Field(
        default_factory=PixelScoreConfig
    )
    dominance: DominanceConfig = Field(
        default_factory=DominanceConfig
    )