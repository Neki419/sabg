from __future__ import annotations

from typing import Any

from sabg.analysis.models import RegionDominance
from sabg.image_analysis import AnalyzedCell, ImageAnalysisResult


IMAGE_CSV_FIELDS = (
    "image_id",
    "width_px",
    "height_px",
    "cell_count",
)

CELL_CSV_FIELDS = (
    "image_id",
    "cell_id",
    "class_label",
    "confidence",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "area_px",
    "background_status",
    "background_pixel_count",
    "background_candidate_pixel_count",
    "background_coverage_ratio",
    "analysis_status",
    "cell_total_pixel_count",
    "cell_positive_pixel_count",
    "cell_positive_area_fraction",
    "cell_mean_positive_score",
    "cell_dominance",
    "background_total_pixel_count",
    "background_positive_pixel_count",
    "background_positive_area_fraction",
    "background_mean_positive_score",
    "background_dominance",
    "absolute_excess",
    "relative_dominance",
)


def serialize_result(result: ImageAnalysisResult) -> dict[str, Any]:
    return {
        **serialize_image_row(result),
        "cells": [
            serialize_cell_row(result.image_id, cell)
            for cell in result.cells
        ],
    }


def serialize_image_row(
    result: ImageAnalysisResult,
) -> dict[str, Any]:
    return {
        "image_id": result.image_id,
        "width_px": result.width_px,
        "height_px": result.height_px,
        "cell_count": result.cell_count,
    }


def serialize_cell_row(
    image_id: str,
    cell: AnalyzedCell,
) -> dict[str, Any]:
    detection = cell.detection
    background_region = cell.background.region
    color = cell.color_analysis

    row: dict[str, Any] = {
        "image_id": image_id,
        "cell_id": cell.cell_id,
        "class_label": detection.class_label,
        "confidence": detection.confidence,
        "x_min": detection.box.x_min,
        "y_min": detection.box.y_min,
        "x_max": detection.box.x_max,
        "y_max": detection.box.y_max,
        "area_px": detection.area_px,
        "background_status": cell.background.status.value,
        "background_pixel_count": (
            background_region.pixel_count
            if background_region is not None
            else None
        ),
        "background_candidate_pixel_count": (
            background_region.candidate_pixel_count
            if background_region is not None
            else None
        ),
        "background_coverage_ratio": (
            background_region.coverage_ratio
            if background_region is not None
            else None
        ),
        "analysis_status": color.status.value,
        "absolute_excess": color.absolute_excess,
        "relative_dominance": color.relative_dominance,
    }
    row.update(_serialize_region("cell", color.cell))
    row.update(_serialize_region("background", color.background))
    return row


def _serialize_region(
    prefix: str,
    region: RegionDominance | None,
) -> dict[str, Any]:
    names = (
        "total_pixel_count",
        "positive_pixel_count",
        "positive_area_fraction",
        "mean_positive_score",
        "dominance",
    )
    return {
        f"{prefix}_{name}": (
            getattr(region, name) if region is not None else None
        )
        for name in names
    }
