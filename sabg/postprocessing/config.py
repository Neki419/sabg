from __future__ import annotations

from pydantic import Field

from sabg.config.base import ConfigModel


class DetectionPostprocessingConfig(ConfigModel):
    """Настройки фильтрации и обработки предсказаний Mask R-CNN."""

    minimum_confidence: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description=(
            "Минимальная уверенность модели для сохранения объекта."
        ),
    )

    mask_probability_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Порог преобразования вероятностной маски "
            "в бинарную маску."
        ),
    )

    erosion_radius_px: int = Field(
        default=0,
        ge=0,
        description=(
            "Толщина слоя, удаляемого с границы бинарной маски. "
            "Нулевое значение отключает эрозию."
        ),
    )

    minimum_area_px: int | None = Field(
        default=200,
        ge=0,
        description=(
            "Минимальная площадь маски после эрозии. "
            "None отключает фильтрацию по площади."
        ),
    )

    remove_disconnected_masks: bool = Field(
        default=True,
        description=(
            "Удалять маски, состоящие более чем из одного "
            "связного компонента."
        ),
    )

    component_connectivity: int = Field(
        default=2,
        ge=1,
        le=2,
        description=(
            "Связность пикселей: 1 — только по сторонам, "
            "2 — по сторонам и диагоналям."
        ),
    )

    remove_border_touching_masks: bool = Field(
        default=False,
        description=(
            "Удалять маски, касающиеся границы изображения."
        ),
    )