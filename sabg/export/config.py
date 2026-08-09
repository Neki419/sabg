from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field

from sabg.config.base import ConfigModel


class ExistingFilePolicy(StrEnum):
    ERROR = "error"
    OVERWRITE = "overwrite"


class DiagnosticImageFormat(StrEnum):
    PNG = "png"
    TIFF = "tiff"


class NumericalFormat(StrEnum):
    JSON = "json"
    CSV = "csv"


class NumericalExportConfig(ConfigModel):
    formats: tuple[NumericalFormat, ...] = (
        NumericalFormat.JSON,
        NumericalFormat.CSV,
    )


class DiagnosticExportConfig(ConfigModel):
    enabled: bool = False
    image_format: DiagnosticImageFormat = DiagnosticImageFormat.PNG
    save_board: bool = True
    save_detection_panel: bool = False
    save_analysis_regions_panel: bool = False
    save_pixel_score_panel: bool = False
    save_relative_dominance_panel: bool = False


class ExportConfig(ConfigModel):
    enabled: bool = False
    root_directory: Path = Path("output")
    group_by_source_folder: bool = True
    existing_file_policy: ExistingFilePolicy = ExistingFilePolicy.ERROR
    numerical: NumericalExportConfig = Field(
        default_factory=NumericalExportConfig
    )
    diagnostics: DiagnosticExportConfig = Field(
        default_factory=DiagnosticExportConfig
    )
