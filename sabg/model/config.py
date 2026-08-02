from __future__ import annotations

from pydantic import Field

from sabg.config.base import ConfigModel
from sabg.runtime import RuntimeConfig


class ModelArchitectureConfig(ConfigModel):
    """
    Архитектура Mask R-CNN.

    Значения должны соответствовать архитектуре,
    использованной при обучении весов.
    """

    num_classes: int = Field(
        default=2,
        ge=2,
        description="Количество классов, включая фон.",
    )

    anchor_sizes: tuple[tuple[int, ...], ...] = Field(
        default=(
            (32,),
            (64,),
            (128,),
            (256,),
            (512,),
        ),
        description="Размеры якорей для уровней пирамиды признаков.",
    )

    anchor_aspect_ratios: tuple[float, ...] = Field(
        default=(0.25, 0.5, 1.0, 2.0, 4.0),
        description="Допустимые отношения сторон якорей.",
    )

    mask_hidden_channels: tuple[int, ...] = Field(
        default=(256, 256, 256, 256),
        description="Количество каналов во внутренних слоях mask-head.",
    )

    mask_dilation: int = Field(
        default=1,
        ge=1,
        description="Расширение свёрток в mask-head.",
    )


class ModelWeightsConfig(ConfigModel):
    repository_id: str = Field(
        default="Neki419/sabg",
        description="Репозиторий модели на Hugging Face.",
    )

    filename: str = Field(
        default="maskrcnn_weights.pth",
        description="Имя файла с весами.",
    )


class ModelConfig(ConfigModel):
    architecture: ModelArchitectureConfig = Field(
        default_factory=ModelArchitectureConfig
    )
    weights: ModelWeightsConfig = Field(
        default_factory=ModelWeightsConfig
    )
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig())