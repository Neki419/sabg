"""Фильтрация предсказаний Mask R-CNN до измерения цвета."""

import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure, label

from .config import SegmentationConfig
from .structures import Cell


def _mask_rejection(mask, analysis_mask, config, connectivity):
    area = int(analysis_mask.sum())
    if not area:
        return "empty_after_erosion"
    if config.min_area_px is not None and area < config.min_area_px:
        return "minimum_area"
    if config.remove_disconnected_masks and label(mask, structure=connectivity)[1] > 1:
        return "disconnected_mask"
    if config.remove_border_touching_masks and (mask[[0, -1], :].any() or mask[:, [0, -1]].any()):
        return "border_touching"
    return None


def filter_predictions(
    predictions: dict, config: SegmentationConfig, *, rejected: dict[str, int] | None = None
) -> list[Cell]:
    """Сохранить исходный контур и отдельную маску без краевых пикселей."""
    cells = []
    connectivity = generate_binary_structure(2, config.component_connectivity)
    kernel = np.ones((3, 3), dtype=bool)

    for index, score in enumerate(predictions["scores"]):
        confidence = float(score.item())
        if confidence < config.min_confidence:
            reason = "low_confidence"
        else:
            probabilities = predictions["masks"][index, 0].detach().cpu().numpy()
            mask = probabilities >= config.mask_probability_threshold
            analysis_mask = mask
            if config.erosion_radius_px:
                analysis_mask = binary_erosion(mask, kernel, iterations=config.erosion_radius_px)
            reason = _mask_rejection(mask, analysis_mask, config, connectivity)

        if reason is not None:
            if rejected is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue

        cells.append(Cell(
            id=len(cells) + 1,
            class_label=int(predictions["labels"][index].item()),
            confidence=confidence,
            box=tuple(predictions["boxes"][index].tolist()),
            mask=mask,
            analysis_mask=analysis_mask,
        ))
    return cells
