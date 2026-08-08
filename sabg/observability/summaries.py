from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from sabg.analysis import CellColorAnalysisStatus
from sabg.background import BackgroundRegionStatus, LocalBackgroundResult
from sabg.image_analysis.models import AnalyzedCell, ImageAnalysisResult
from sabg.model import RawImagePrediction
from sabg.postprocessing import (
    CellDetection,
    CellDetectionResult,
)


def numeric_summary(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)

    if array.size == 0:
        return {"count": 0}

    return {
        "count": int(array.size),
        "minimum": round(float(np.min(array)), 6),
        "mean": round(float(np.mean(array)), 6),
        "median": round(float(np.median(array)), 6),
        "p90": round(float(np.percentile(array, 90)), 6),
        "maximum": round(float(np.max(array)), 6),
    }


def summarize_raw_prediction(
    prediction: RawImagePrediction,
) -> dict[str, Any]:
    return {
        "raw_detection_count": len(prediction),
        "confidence": numeric_summary(
            prediction.scores.detach().cpu().tolist()
        ),
    }


def summarize_detection_result(
    result: CellDetectionResult,
) -> dict[str, Any]:
    return {
        "accepted_cell_count": len(result.cells),
        "rejected_by_reason": dict(
            result.statistics.rejected_by_reason
        ),
        "mask_area_px": summarize_cell_areas(result.cells),
    }


def summarize_cell_areas(
    cells: Sequence[CellDetection],
) -> dict[str, float | int]:
    return numeric_summary(
        cell.area_px
        for cell in cells
    )


def summarize_background_results(
    results: Sequence[LocalBackgroundResult],
) -> dict[str, Any]:
    statuses = Counter(
        result.status.value
        for result in results
    )

    available_regions = [
        result.region
        for result in results
        if result.region is not None
    ]

    available_count = statuses.get(
        BackgroundRegionStatus.AVAILABLE.value,
        0,
    )
    total_count = len(results)

    return {
        "available_count": available_count,
        "unavailable_count": total_count - available_count,
        "availability_ratio": _safe_ratio(
            available_count,
            total_count,
        ),
        "unavailable_by_reason": {
            status: count
            for status, count in statuses.items()
            if status != BackgroundRegionStatus.AVAILABLE.value
        },
        "pixel_count": numeric_summary(
            region.pixel_count
            for region in available_regions
        ),
        "coverage_ratio": numeric_summary(
            region.coverage_ratio
            for region in available_regions
        ),
    }


def summarize_cells(
    cells: Sequence[AnalyzedCell],
) -> dict[str, Any]:
    complete_cells = [
        cell
        for cell in cells
        if (
            cell.color_analysis.status
            == CellColorAnalysisStatus.COMPLETE
        )
    ]

    return {
        "cell_dominance": numeric_summary(
            cell.color_analysis.cell.dominance
            for cell in cells
        ),
        "background_dominance": numeric_summary(
            cell.color_analysis.background.dominance
            for cell in complete_cells
            if cell.color_analysis.background is not None
        ),
        "absolute_excess": numeric_summary(
            cell.color_analysis.absolute_excess
            for cell in complete_cells
            if cell.color_analysis.absolute_excess is not None
        ),
        "relative_dominance": numeric_summary(
            cell.color_analysis.relative_dominance
            for cell in complete_cells
            if cell.color_analysis.relative_dominance is not None
        ),
    }


def summarize_sample_images(
    images: Sequence[ImageAnalysisResult],
) -> dict[str, Any]:
    all_cells = [
        cell
        for image in images
        for cell in image.cells
    ]

    return {
        "image_count": len(images),
        "empty_image_count": sum(
            image.is_empty
            for image in images
        ),
        "accepted_cell_count": len(all_cells),
        **summarize_cells(tuple(all_cells)),
    }


def summarize_config(config: Any) -> Mapping[str, Any]:
    if hasattr(config, "model_dump"):
        return config.model_dump(mode="json")

    return {}


def _safe_ratio(
    numerator: int,
    denominator: int,
) -> float:
    if denominator == 0:
        return 0.0

    return round(numerator / denominator, 6)
