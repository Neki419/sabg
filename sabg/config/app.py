from __future__ import annotations

from pydantic import Field

from sabg.analysis.config import CellColorAnalysisConfig
from sabg.background.config import LocalBackgroundConfig
from sabg.image_sources.config import FolderImageSourceConfig
from sabg.model.config import ModelConfig
from sabg.observability.config import LoggingConfig
from sabg.postprocessing.config import (
    DetectionPostprocessingConfig,
)
from sabg.runtime.config import RuntimeConfig
from sabg.image_analysis.diagnostic.config import VisualizationConfig

from .base import ConfigModel


class AppConfig(ConfigModel):
    """
    Полная конфигурация приложения.

    Корневая модель только объединяет настройки отдельных модулей.
    """

    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig
    )

    model: ModelConfig = Field(
        default_factory=ModelConfig
    )

    postprocessing: DetectionPostprocessingConfig = Field(
        default_factory=DetectionPostprocessingConfig
    )

    background: LocalBackgroundConfig = Field(
        default_factory=LocalBackgroundConfig
    )

    analysis: CellColorAnalysisConfig = Field(
        default_factory=CellColorAnalysisConfig
    )

    image_loading: FolderImageSourceConfig = Field(
        default_factory=FolderImageSourceConfig
    )
    visualization: VisualizationConfig = Field(
        default_factory=VisualizationConfig
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig
    )
