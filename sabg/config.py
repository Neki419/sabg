"""Настройки эксперимента. Все значения по умолчанию заданы здесь."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Fraction = Annotated[float, Field(ge=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, validate_default=True, allow_inf_nan=False
    )


class ModelConfig(Settings):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    repository: str = "Neki419/sabg"
    weights: str = "maskrcnn_weights.pth"
    revision: str | None = None


class SegmentationConfig(Settings):
    min_confidence: Fraction = 0.7
    mask_probability_threshold: Fraction = 0.5
    erosion_radius_px: int = Field(3, ge=0)
    min_area_px: int | None = Field(200, ge=0)
    remove_disconnected_masks: bool = True
    component_connectivity: Literal[1, 2] = 2
    remove_border_touching_masks: bool = False


class BackgroundConfig(Settings):
    inner_radius_px: int = Field(10, ge=0)
    outer_radius_px: int = Field(40, gt=0)
    cell_exclusion_buffer_px: int = Field(2, ge=0)
    minimum_pixel_count: int = Field(200, gt=0)
    minimum_coverage_ratio: Fraction = 0.25

    @model_validator(mode="after")
    def check_ring(self):
        if not self.cell_exclusion_buffer_px <= self.inner_radius_px < self.outer_radius_px:
            raise ValueError("Для фона требуется буфер ≤ внутренний радиус < внешний радиус")
        return self


class MetricsConfig(Settings):
    hue_min_deg: float = 100
    hue_max_deg: float = 240
    hue_transition_margin_deg: float = Field(25, ge=0)
    saturation_minimum: Fraction = 0.15
    saturation_full_score: Fraction = 0.40
    value_minimum: Fraction = 0.08
    value_full_score: Fraction = 0.50
    positive_pixel_threshold: Fraction = 0.05
    normalization_epsilon: float = Field(1e-6, gt=0)

    @model_validator(mode="after")
    def check_ranges(self):
        margin = self.hue_transition_margin_deg
        if not margin <= self.hue_min_deg < self.hue_max_deg <= 360 - margin:
            raise ValueError("Диапазон оттенков с учётом переходов должен лежать в 0…360°")
        if self.saturation_minimum >= self.saturation_full_score:
            raise ValueError("saturation_minimum должен быть меньше saturation_full_score")
        if self.value_minimum >= self.value_full_score:
            raise ValueError("value_minimum должен быть меньше value_full_score")
        return self


class VisualizationConfig(Settings):
    overlay_alpha: Fraction = 0.35
    contour_thickness_px: int = Field(2, ge=1)
    font_scale: float = Field(0.65, gt=0)
    font_thickness_px: int = Field(1, ge=1)
    draw_cell_ids: bool = True
    draw_confidence: bool = False
    draw_relative_dominance: bool = False
    maximum_panel_side_px: int = Field(900, ge=200)
    title_height_px: int = Field(40, ge=20)
    board_gap_px: int = Field(8, ge=0)
    dominance_max: float = Field(1.0, gt=0, le=1)


class OutputConfig(Settings):
    directory: Path = Path("results")
    recursive: bool = False
    group_depth: int | None = Field(None, gt=0)
    allowed_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    continue_on_error: bool = True
    save_csv: bool = True
    save_excel: bool = True
    save_masks: bool = False
    save_overlay: bool = False
    diagnostics: Literal["none", "board", "full"] = "none"
    image_format: Literal["png", "tiff"] = "png"


class Config(Settings):
    model: ModelConfig = Field(default_factory=ModelConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def save(self, path: str | Path) -> None:
        data = yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
        Path(path).write_text(data, encoding="utf-8")


def load_config(config: Config | str | Path | None = None) -> Config:
    """Собрать независимую конфигурацию из объекта или частичного YAML."""
    if config is None:
        return Config()
    if isinstance(config, Config):
        return Config.model_validate(config.model_dump())

    data = yaml.safe_load(Path(config).expanduser().read_text(encoding="utf-8"))
    return Config.model_validate({} if data is None else data)
