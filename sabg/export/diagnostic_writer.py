from __future__ import annotations

import re
from pathlib import Path

from sabg.image_analysis import ImageDiagnostic

from .config import DiagnosticExportConfig, ExistingFilePolicy
from .image_writer import write_rgb_image


class DiagnosticWriter:
    def __init__(
        self,
        config: DiagnosticExportConfig,
        *,
        existing_file_policy: ExistingFilePolicy,
    ) -> None:
        self._config = config
        self._existing_file_policy = existing_file_policy

    def write(
        self,
        *,
        image_id: str,
        diagnostic: ImageDiagnostic,
        output_directory: str | Path,
    ) -> tuple[Path, ...]:
        directory = Path(output_directory)
        stem = _safe_file_stem(image_id)
        extension = self._config.image_format.value
        images = (
            (self._config.save_board, "diagnostic", diagnostic.board_rgb),
            (
                self._config.save_detection_panel,
                "detection",
                diagnostic.detection_overlay_rgb,
            ),
            (
                self._config.save_analysis_regions_panel,
                "regions",
                diagnostic.analysis_regions_rgb,
            ),
            (
                self._config.save_pixel_score_panel,
                "pixel_score",
                diagnostic.pixel_score_rgb,
            ),
            (
                self._config.save_relative_dominance_panel,
                "relative",
                diagnostic.relative_dominance_rgb,
            ),
        )

        return tuple(
            write_rgb_image(
                image,
                directory / f"{stem}_{suffix}.{extension}",
                existing_file_policy=self._existing_file_policy,
            )
            for enabled, suffix, image in images
            if enabled
        )


def _safe_file_stem(image_id: str) -> str:
    flattened = image_id.replace("\\", "__").replace("/", "__")
    safe_stem = re.sub(
        r"[^\w.-]+",
        "_",
        Path(flattened).stem,
    ).strip("._")
    if not safe_stem:
        raise ValueError(
            f"Не удалось построить имя файла из image_id={image_id!r}."
        )
    return safe_stem
