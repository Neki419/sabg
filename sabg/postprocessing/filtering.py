from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    generate_binary_structure,
    label,
)

from sabg.model.models import RawImagePrediction

from .config import DetectionPostprocessingConfig
from .models import (
    BinaryMask,
    BoundingBox,
    CellDetection,
    CellDetectionResult,
    CellMasks,
    DetectionPostprocessingStatistics,
    DetectionRejectionReason,
)


class DetectionPostprocessor:
    """
    Преобразует сырые предсказания Mask R-CNN
    в отфильтрованные обнаружения клеток.
    """

    def __init__(
        self,
        config: DetectionPostprocessingConfig,
    ) -> None:
        self._config = config

        self._component_structure = generate_binary_structure(
            rank=2,
            connectivity=config.component_connectivity,
        )

        self._erosion_structure = np.ones(
            (3, 3),
            dtype=np.bool_,
        )

    def process(
        self,
        prediction: RawImagePrediction,
    ) -> CellDetectionResult:
        image_height_px, image_width_px = (
            self._get_image_shape(prediction)
        )

        cells: list[CellDetection] = []
        rejected_by_reason: Counter[str] = Counter()

        for prediction_index in range(len(prediction)):
            cell, rejection_reason = self._process_instance(
                prediction,
                prediction_index=prediction_index,
                cell_id=len(cells) + 1,
            )

            if cell is not None:
                cells.append(cell)
            elif rejection_reason is not None:
                rejected_by_reason[rejection_reason.value] += 1

        return CellDetectionResult(
            image_height_px=image_height_px,
            image_width_px=image_width_px,
            cells=tuple(cells),
            statistics=DetectionPostprocessingStatistics(
                input_count=len(prediction),
                accepted_count=len(cells),
                rejected_by_reason=dict(rejected_by_reason),
            ),
        )

    def _process_instance(
        self,
        prediction: RawImagePrediction,
        *,
        prediction_index: int,
        cell_id: int,
    ) -> tuple[
        CellDetection | None,
        DetectionRejectionReason | None,
    ]:
        class_label = int(
            prediction.labels[prediction_index].item()
        )

        confidence = float(
            prediction.scores[prediction_index].item()
        )

        if confidence < self._config.minimum_confidence:
            return None, DetectionRejectionReason.LOW_CONFIDENCE

        masks = self._build_masks(
            prediction,
            prediction_index=prediction_index,
        )

        if not masks.analysis_mask.any():
            return None, DetectionRejectionReason.EMPTY_AFTER_EROSION

        if not self._has_sufficient_area(masks.analysis_mask):
            return None, DetectionRejectionReason.MINIMUM_AREA

        if (
            self._config.remove_disconnected_masks
            and self._is_disconnected(masks.segmentation_mask)
        ):
            return None, DetectionRejectionReason.DISCONNECTED_MASK

        if (
            self._config.remove_border_touching_masks
            and _touches_image_border(masks.segmentation_mask)
        ):
            return None, DetectionRejectionReason.BORDER_TOUCHING

        box = _build_bounding_box(
            prediction,
            prediction_index=prediction_index,
        )

        return CellDetection(
            cell_id=cell_id,
            class_label=class_label,
            confidence=confidence,
            box=box,
            segmentation_mask=masks.segmentation_mask,
            analysis_mask=masks.analysis_mask,
        ), None

    def _build_masks(
        self,
        prediction: RawImagePrediction,
        *,
        prediction_index: int,
    ) -> CellMasks:
        probabilities = (
            prediction.mask_probabilities[prediction_index]
            .detach()
            .cpu()
            .numpy()
        )

        segmentation_mask = np.asarray(
            probabilities >= self._config.mask_probability_threshold,
            dtype=np.bool_,
        )

        analysis_mask = segmentation_mask

        if self._config.erosion_radius_px > 0:
            analysis_mask = binary_erosion(
                segmentation_mask,
                structure=self._erosion_structure,
                iterations=self._config.erosion_radius_px,
                border_value=0,
            )

        return CellMasks(
            segmentation_mask=segmentation_mask,
            analysis_mask=np.asarray(analysis_mask, dtype=np.bool_),
        )

    def _has_sufficient_area(
        self,
        mask: BinaryMask,
    ) -> bool:
        minimum_area_px = self._config.minimum_area_px

        if minimum_area_px is None:
            return True

        area_px = int(np.count_nonzero(mask))
        return area_px >= minimum_area_px

    def _is_disconnected(
        self,
        mask: BinaryMask,
    ) -> bool:
        _, component_count = label(
            mask,
            structure=self._component_structure,
        )

        return component_count > 1

    @staticmethod
    def _get_image_shape(
        prediction: RawImagePrediction,
    ) -> tuple[int, int]:
        mask_shape = prediction.mask_probabilities.shape

        if len(mask_shape) != 3:
            raise ValueError(
                "Ожидалась форма mask_probabilities [N, H, W], "
                f"получена {tuple(mask_shape)}."
            )

        return int(mask_shape[1]), int(mask_shape[2])


def _build_bounding_box(
    prediction: RawImagePrediction,
    *,
    prediction_index: int,
) -> BoundingBox:
    coordinates = (
        prediction.boxes[prediction_index]
        .detach()
        .cpu()
        .tolist()
    )

    if len(coordinates) != 4:
        raise ValueError(
            "Ограничивающий прямоугольник должен содержать "
            f"четыре координаты, получено {len(coordinates)}."
        )

    x_min, y_min, x_max, y_max = map(float, coordinates)

    return BoundingBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def _touches_image_border(mask: BinaryMask) -> bool:
    return bool(
        mask[0, :].any()
        or mask[-1, :].any()
        or mask[:, 0].any()
        or mask[:, -1].any()
    )
