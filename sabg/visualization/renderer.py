from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from sabg.analysis.models import PixelScoreMap
from sabg.image_analysis.models import (
    AnalyzedCell,
    ImageAnalysisResult,
    ImageInput,
)

from .colors import (
    ANALYSIS,
    BACKGROUND,
    BACKGROUND_UNAVAILABLE,
    BLACK,
    DARK_GRAY,
    GRAY,
    SEGMENTATION,
    TEXT,
    TEXT_OUTLINE,
    WHITE,
    RGBColor,
)
from .config import VisualizationConfig
from .models import (
    ImageDiagnosticVisualization,
    RGBImage,
)


class ImageDiagnosticRenderer:
    """
    Создаёт диагностические панели для одного изображения.

    Renderer не меняет исходное изображение, не сохраняет файлы
    и не выполняет повторный анализ.
    """

    def __init__(
        self,
        config: VisualizationConfig,
    ) -> None:
        self._config = config
        self._inferno_lut = _build_inferno_lut()

    def render(
        self,
        *,
        image: ImageInput,
        result: ImageAnalysisResult,
        score_map: PixelScoreMap,
    ) -> ImageDiagnosticVisualization:
        self._validate_inputs(
            image=image,
            result=result,
            score_map=score_map,
        )

        detection_overlay = self._render_detection_overlay(
            image.pixels_rgb,
            result.cells,
        )

        analysis_regions = self._render_analysis_regions(
            image.pixels_rgb,
            result.cells,
        )

        pixel_score = self._render_pixel_score(
            score_map,
            result.cells,
        )

        relative_dominance = (
            self._render_relative_dominance(
                image_shape=score_map.image_shape,
                cells=result.cells,
            )
        )

        board = self._compose_board(
            (
                ("Detection", detection_overlay),
                ("Analysis regions", analysis_regions),
                ("Pixel score", pixel_score),
                ("Relative dominance", relative_dominance),
            )
        )

        return ImageDiagnosticVisualization(
            detection_overlay_rgb=detection_overlay,
            analysis_regions_rgb=analysis_regions,
            pixel_score_rgb=pixel_score,
            relative_dominance_rgb=relative_dominance,
            board_rgb=board,
        )

    def _render_detection_overlay(
        self,
        image_rgb: RGBImage,
        cells: Sequence[AnalyzedCell],
    ) -> RGBImage:
        panel = image_rgb.copy()

        if not cells:
            _draw_centered_message(
                panel,
                "NO CELLS",
                color=BACKGROUND_UNAVAILABLE,
            )
            return panel

        drawing_scale = self._drawing_scale(panel.shape[:2])

        for cell in cells:
            detection = cell.detection

            _draw_mask_contour(
                panel,
                detection.segmentation_mask,
                color=SEGMENTATION,
                thickness=drawing_scale.contour_thickness,
            )

            if self._config.draw_cell_ids:
                label = self._build_cell_label(cell)

                _draw_mask_label(
                    panel,
                    detection.segmentation_mask,
                    label,
                    font_scale=drawing_scale.font_scale,
                    font_thickness=drawing_scale.font_thickness,
                )

        return panel

    def _render_analysis_regions(
        self,
        image_rgb: RGBImage,
        cells: Sequence[AnalyzedCell],
    ) -> RGBImage:
        panel = image_rgb.copy()

        if not cells:
            _draw_centered_message(
                panel,
                "NO CELLS",
                color=BACKGROUND_UNAVAILABLE,
            )
            return panel

        drawing_scale = self._drawing_scale(panel.shape[:2])

        background_union = np.zeros(
            panel.shape[:2],
            dtype=np.bool_,
        )
        analysis_union = np.zeros(
            panel.shape[:2],
            dtype=np.bool_,
        )

        for cell in cells:
            analysis_union |= cell.detection.analysis_mask

            background_region = cell.background.region
            if background_region is not None:
                background_union |= background_region.mask

        panel = _blend_mask(
            panel,
            background_union,
            color=BACKGROUND,
            alpha=self._config.overlay_alpha,
        )

        panel = _blend_mask(
            panel,
            analysis_union,
            color=ANALYSIS,
            alpha=self._config.overlay_alpha,
        )

        for cell in cells:
            detection = cell.detection
            background_region = cell.background.region

            segmentation_color = (
                SEGMENTATION
                if background_region is not None
                else BACKGROUND_UNAVAILABLE
            )

            _draw_mask_contour(
                panel,
                detection.segmentation_mask,
                color=segmentation_color,
                thickness=drawing_scale.contour_thickness,
            )

            _draw_mask_contour(
                panel,
                detection.analysis_mask,
                color=ANALYSIS,
                thickness=drawing_scale.contour_thickness,
            )

            if background_region is not None:
                _draw_mask_contour(
                    panel,
                    background_region.mask,
                    color=BACKGROUND,
                    thickness=drawing_scale.contour_thickness,
                )

            if self._config.draw_cell_ids:
                _draw_mask_label(
                    panel,
                    detection.analysis_mask,
                    str(detection.cell_id),
                    font_scale=drawing_scale.font_scale,
                    font_thickness=drawing_scale.font_thickness,
                )

        return panel

    def _render_pixel_score(
        self,
        score_map: PixelScoreMap,
        cells: Sequence[AnalyzedCell],
    ) -> RGBImage:
        panel = _apply_inferno_colormap(
            score_map.values,
            lut=self._inferno_lut,
        )

        drawing_scale = self._drawing_scale(panel.shape[:2])

        for cell in cells:
            _draw_mask_contour(
                panel,
                cell.detection.analysis_mask,
                color=WHITE,
                thickness=drawing_scale.contour_thickness,
            )

            if self._config.draw_cell_ids:
                _draw_mask_label(
                    panel,
                    cell.detection.analysis_mask,
                    str(cell.detection.cell_id),
                    font_scale=drawing_scale.font_scale,
                    font_thickness=drawing_scale.font_thickness,
                )

        _draw_score_bar(
            panel,
            lut=self._inferno_lut,
        )

        return panel

    def _render_relative_dominance(
        self,
        *,
        image_shape: tuple[int, int],
        cells: Sequence[AnalyzedCell],
    ) -> RGBImage:
        height, width = image_shape

        panel = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        drawing_scale = self._drawing_scale(panel.shape[:2])

        # Более уверенные обнаружения рисуются поверх менее уверенных.
        ordered_cells = sorted(
            cells,
            key=lambda cell: cell.detection.confidence,
        )

        for cell in ordered_cells:
            relative_dominance = (
                cell.color_analysis.relative_dominance
            )

            if relative_dominance is None:
                color = GRAY
            else:
                color = _score_to_color(
                    relative_dominance,
                    lut=self._inferno_lut,
                )

            mask = cell.detection.analysis_mask
            panel[mask] = color

        for cell in cells:
            relative_dominance = (
                cell.color_analysis.relative_dominance
            )

            contour_color = (
                WHITE
                if relative_dominance is not None
                else BACKGROUND_UNAVAILABLE
            )

            _draw_mask_contour(
                panel,
                cell.detection.analysis_mask,
                color=contour_color,
                thickness=drawing_scale.contour_thickness,
            )

            if self._config.draw_cell_ids:
                label = str(cell.detection.cell_id)

                if (
                    self._config.draw_relative_dominance
                    and relative_dominance is not None
                ):
                    label += f" {relative_dominance:.2f}"

                _draw_mask_label(
                    panel,
                    cell.detection.analysis_mask,
                    label,
                    font_scale=drawing_scale.font_scale,
                    font_thickness=drawing_scale.font_thickness,
                )

        _draw_score_bar(
            panel,
            lut=self._inferno_lut,
        )

        return panel

    def _build_cell_label(
        self,
        cell: AnalyzedCell,
    ) -> str:
        detection = cell.detection
        label = str(detection.cell_id)

        if self._config.draw_confidence:
            label += f" c={detection.confidence:.2f}"

        if self._config.draw_relative_dominance:
            relative = cell.color_analysis.relative_dominance

            if relative is not None:
                label += f" d={relative:.2f}"
            else:
                label += " d=n/a"

        return label

    def _compose_board(
        self,
        panels: Sequence[tuple[str, RGBImage]],
    ) -> RGBImage:
        if len(panels) != 4:
            raise ValueError(
                "Диагностическая доска должна содержать четыре панели."
            )

        prepared_panels = tuple(
            self._prepare_board_panel(
                title=title,
                image=image,
            )
            for title, image in panels
        )

        panel_height = max(
            panel.shape[0]
            for panel in prepared_panels
        )
        panel_width = max(
            panel.shape[1]
            for panel in prepared_panels
        )

        normalized_panels = tuple(
            _pad_to_size(
                panel,
                height=panel_height,
                width=panel_width,
                color=DARK_GRAY,
            )
            for panel in prepared_panels
        )

        gap = self._config.board_gap_px

        horizontal_gap = np.full(
            (panel_height, gap, 3),
            DARK_GRAY,
            dtype=np.uint8,
        )

        top_row = np.concatenate(
            (
                normalized_panels[0],
                horizontal_gap,
                normalized_panels[1],
            ),
            axis=1,
        )

        bottom_row = np.concatenate(
            (
                normalized_panels[2],
                horizontal_gap,
                normalized_panels[3],
            ),
            axis=1,
        )

        vertical_gap = np.full(
            (gap, top_row.shape[1], 3),
            DARK_GRAY,
            dtype=np.uint8,
        )

        return np.concatenate(
            (
                top_row,
                vertical_gap,
                bottom_row,
            ),
            axis=0,
        )

    def _prepare_board_panel(
        self,
        *,
        title: str,
        image: RGBImage,
    ) -> RGBImage:
        resized = _resize_to_maximum_side(
            image,
            maximum_side_px=self._config.maximum_panel_side_px,
        )

        return _add_title(
            resized,
            title=title,
            title_height_px=self._config.title_height_px,
        )

    def _drawing_scale(
        self,
        image_shape: tuple[int, int],
    ) -> _DrawingScale:
        height, width = image_shape
        maximum_side = max(height, width)

        shrink_factor = max(
            1.0,
            maximum_side / self._config.maximum_panel_side_px,
        )

        return _DrawingScale(
            contour_thickness=max(
                1,
                round(
                    self._config.contour_thickness_px
                    * shrink_factor
                ),
            ),
            font_scale=(
                self._config.font_scale
                * shrink_factor
            ),
            font_thickness=max(
                1,
                round(
                    self._config.font_thickness_px
                    * shrink_factor
                ),
            ),
        )

    @staticmethod
    def _validate_inputs(
        *,
        image: ImageInput,
        result: ImageAnalysisResult,
        score_map: PixelScoreMap,
    ) -> None:
        image_shape = image.pixels_rgb.shape

        if (
            len(image_shape) != 3
            or image_shape[2] != 3
            or image.pixels_rgb.dtype != np.uint8
        ):
            raise ValueError(
                "ImageInput должен содержать RGB uint8 "
                f"формы [H, W, 3], получено {image_shape} "
                f"и dtype={image.pixels_rgb.dtype}."
            )

        height, width = image_shape[:2]

        if score_map.image_shape != (height, width):
            raise ValueError(
                "PixelScoreMap не совпадает с изображением: "
                f"{score_map.image_shape} != {(height, width)}."
            )

        if (
            result.height_px != height
            or result.width_px != width
        ):
            raise ValueError(
                "Размер ImageAnalysisResult не совпадает "
                "с размером исходного изображения."
            )

        for cell in result.cells:
            masks = (
                cell.detection.segmentation_mask,
                cell.detection.analysis_mask,
            )

            for mask in masks:
                if mask.shape != (height, width):
                    raise ValueError(
                        "Размер маски клетки "
                        f"{cell.detection.cell_id} не совпадает "
                        "с размером изображения."
                    )

            background = cell.background.region

            if (
                background is not None
                and background.mask.shape != (height, width)
            ):
                raise ValueError(
                    "Размер маски фона клетки "
                    f"{cell.detection.cell_id} не совпадает "
                    "с размером изображения."
                )


class _DrawingScale:
    def __init__(
        self,
        *,
        contour_thickness: int,
        font_scale: float,
        font_thickness: int,
    ) -> None:
        self.contour_thickness = contour_thickness
        self.font_scale = font_scale
        self.font_thickness = font_thickness


def _draw_mask_contour(
    image: RGBImage,
    mask: np.ndarray,
    *,
    color: RGBColor,
    thickness: int,
) -> None:
    contours = _find_mask_contours(mask)

    if not contours:
        return

    cv2.drawContours(
        image,
        contours,
        contourIdx=-1,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )


def _find_mask_contours(
    mask: np.ndarray,
) -> list[np.ndarray]:
    binary = np.ascontiguousarray(
        mask.astype(np.uint8) * 255
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    return contours


def _blend_mask(
    image: RGBImage,
    mask: np.ndarray,
    *,
    color: RGBColor,
    alpha: float,
) -> RGBImage:
    result = image.copy()

    if not mask.any() or alpha == 0.0:
        return result

    source_pixels = result[mask].astype(np.float32)
    color_array = np.asarray(color, dtype=np.float32)

    blended_pixels = (
        source_pixels * (1.0 - alpha)
        + color_array * alpha
    )

    result[mask] = np.clip(
        blended_pixels,
        0,
        255,
    ).astype(np.uint8)

    return result


def _draw_mask_label(
    image: RGBImage,
    mask: np.ndarray,
    text: str,
    *,
    font_scale: float,
    font_thickness: int,
) -> None:
    center = _mask_centroid(mask)

    if center is None:
        return

    _draw_outlined_text(
        image,
        text=text,
        origin=center,
        font_scale=font_scale,
        font_thickness=font_thickness,
    )


def _mask_centroid(
    mask: np.ndarray,
) -> tuple[int, int] | None:
    moments = cv2.moments(
        mask.astype(np.uint8)
    )

    if moments["m00"] == 0:
        return None

    x = int(moments["m10"] / moments["m00"])
    y = int(moments["m01"] / moments["m00"])

    return x, y


def _draw_outlined_text(
    image: RGBImage,
    *,
    text: str,
    origin: tuple[int, int],
    font_scale: float,
    font_thickness: int,
) -> None:
    x, y = origin

    text_size, baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        font_thickness,
    )

    text_width, text_height = text_size

    x = max(0, min(
        x - text_width // 2,
        image.shape[1] - text_width,
    ))
    y = max(
        text_height,
        min(
            y + text_height // 2,
            image.shape[0] - baseline,
        ),
    )

    outline_thickness = font_thickness + 2

    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        TEXT_OUTLINE,
        outline_thickness,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        TEXT,
        font_thickness,
        lineType=cv2.LINE_AA,
    )


def _draw_centered_message(
    image: RGBImage,
    text: str,
    *,
    color: RGBColor,
) -> None:
    height, width = image.shape[:2]
    font_scale = max(0.8, min(height, width) / 700.0)
    thickness = max(2, round(font_scale * 2))

    text_size, _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )

    text_width, text_height = text_size

    origin = (
        max(0, (width - text_width) // 2),
        max(text_height, (height + text_height) // 2),
    )

    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        BLACK,
        thickness + 3,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def _build_inferno_lut() -> RGBImage:
    grayscale = np.arange(
        256,
        dtype=np.uint8,
    ).reshape(256, 1)

    lut_bgr = cv2.applyColorMap(
        grayscale,
        cv2.COLORMAP_INFERNO,
    )

    return cv2.cvtColor(
        lut_bgr,
        cv2.COLOR_BGR2RGB,
    ).reshape(256, 3)


def _apply_inferno_colormap(
    values: np.ndarray,
    *,
    lut: RGBImage,
) -> RGBImage:
    normalized = np.clip(
        values,
        0.0,
        1.0,
    )

    indexes = np.rint(
        normalized * 255.0
    ).astype(np.uint8)

    return lut[indexes]


def _score_to_color(
    score: float,
    *,
    lut: RGBImage,
) -> RGBColor:
    index = round(
            np.clip(score, 0.0, 1.0) * 255.0
        )

    color = lut[index]

    return (
        int(color[0]),
        int(color[1]),
        int(color[2]),
    )


def _draw_score_bar(
    image: RGBImage,
    *,
    lut: RGBImage,
) -> None:
    height, width = image.shape[:2]

    margin = max(8, round(min(height, width) * 0.015))
    bar_width = max(12, round(width * 0.018))
    bar_height = max(80, round(height * 0.22))

    x1 = width - margin - bar_width
    x2 = width - margin
    y1 = margin
    y2 = min(height - margin, y1 + bar_height)

    if x1 < 0 or y2 <= y1:
        return

    indexes = np.linspace(
        255,
        0,
        y2 - y1,
    ).astype(np.uint8)

    bar = lut[indexes]
    bar = np.repeat(
        bar[:, np.newaxis, :],
        bar_width,
        axis=1,
    )

    image[y1:y2, x1:x2] = bar

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        WHITE,
        thickness=1,
    )


def _resize_to_maximum_side(
    image: RGBImage,
    *,
    maximum_side_px: int,
) -> RGBImage:
    height, width = image.shape[:2]
    current_maximum = max(height, width)

    if current_maximum <= maximum_side_px:
        return image.copy()

    scale = maximum_side_px / current_maximum

    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))

    return cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )


def _add_title(
    image: RGBImage,
    *,
    title: str,
    title_height_px: int,
) -> RGBImage:
    title_bar = np.full(
        (title_height_px, image.shape[1], 3),
        DARK_GRAY,
        dtype=np.uint8,
    )

    font_scale = max(
        0.45,
        title_height_px / 55.0,
    )
    font_thickness = max(
        1,
        round(title_height_px / 30),
    )

    text_size, _ = cv2.getTextSize(
        title,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        font_thickness,
    )

    _, text_height = text_size

    cv2.putText(
        title_bar,
        title,
        (
            12,
            (title_height_px + text_height) // 2,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        WHITE,
        font_thickness,
        lineType=cv2.LINE_AA,
    )

    return np.concatenate(
        (title_bar, image),
        axis=0,
    )


def _pad_to_size(
    image: RGBImage,
    *,
    height: int,
    width: int,
    color: RGBColor,
) -> RGBImage:
    result = np.full(
        (height, width, 3),
        color,
        dtype=np.uint8,
    )

    y_offset = (height - image.shape[0]) // 2
    x_offset = (width - image.shape[1]) // 2

    result[
        y_offset:y_offset + image.shape[0],
        x_offset:x_offset + image.shape[1],
    ] = image

    return result