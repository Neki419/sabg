from __future__ import annotations

from pydantic import Field, model_validator
from typing_extensions import Self

from sabg.config.base import ConfigModel


class LocalBackgroundConfig(ConfigModel):
    """Настройки построения локального фона клетки."""

    inner_radius_px: int = Field(
        default=10,
        ge=0,
        description=(
            "Минимальное расстояние от маски клетки "
            "до локального фона."
        ),
    )

    outer_radius_px: int = Field(
        default=40,
        gt=0,
        description=(
            "Максимальное расстояние от маски клетки "
            "до локального фона."
        ),
    )

    cell_exclusion_buffer_px: int = Field(
        default=2,
        ge=0,
        description=(
            "Дополнительный пояс вокруг всех клеток, "
            "исключаемый из локального фона."
        ),
    )

    minimum_pixel_count: int = Field(
        default=200,
        gt=0,
        description=(
            "Минимальное количество пикселей, необходимое "
            "для надёжной оценки локального фона."
        ),
    )

    minimum_coverage_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Минимальная доля исходного кольца, оставшаяся "
            "после исключения других клеток."
        ),
    )

    @model_validator(mode="after")
    def validate_radii(self) -> Self:
        if self.outer_radius_px <= self.inner_radius_px:
            raise ValueError(
                "outer_radius_px должен быть больше inner_radius_px."
            )

        if self.cell_exclusion_buffer_px > self.inner_radius_px:
            raise ValueError(
                "cell_exclusion_buffer_px не должен быть больше "
                "inner_radius_px, иначе он изменит внутренний "
                "радиус фонового кольца."
            )

        return self