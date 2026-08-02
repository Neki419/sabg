from __future__ import annotations

from sabg.analysis import CellColorAnalyzer, PixelScoreCalculator, PixelScoreMap
from sabg.background import LocalBackgroundBuilder, LocalBackgroundResult
from sabg.model import CellSegmenter
from sabg.postprocessing import CellDetection, DetectionPostprocessor

from .models import (
    AnalyzedCell,
    ImageAnalysisResult,
    ImageInput,
)
from .preprocessing import prepare_model_input


class ImageAnalysisPipeline:
    """Выполняет полный анализ одного изображения."""

    def __init__(
        self,
        *,
        segmenter: CellSegmenter,
        detection_postprocessor: DetectionPostprocessor,
        background_builder: LocalBackgroundBuilder,
        pixel_score_calculator: PixelScoreCalculator,
        cell_color_analyzer: CellColorAnalyzer,
    ) -> None:
        self._segmenter = segmenter
        self._detection_postprocessor = detection_postprocessor
        self._background_builder = background_builder
        self._pixel_score_calculator = pixel_score_calculator
        self._cell_color_analyzer = cell_color_analyzer

    def run(
        self,
        image: ImageInput,
    ) -> ImageAnalysisResult:
        image_tensor = prepare_model_input(image)

        raw_prediction = self._segmenter.predict(
            (image_tensor,)
        )[0]

        detection_result = (
            self._detection_postprocessor.process(
                raw_prediction
            )
        )

        if detection_result.is_empty:
            return ImageAnalysisResult(
                image_id=image.image_id,
                width_px=image.width_px,
                height_px=image.height_px,
                cells=(),
            )

        background_results = self._background_builder.build(
            detection_result.cells
        )

        backgrounds_by_cell_id = {
            result.cell_id: result
            for result in background_results
        }

        score_map = self._pixel_score_calculator.calculate(
            image.pixels_rgb
        )

        analyzed_cells = tuple(
            self._analyze_cell(
                score_map=score_map,
                cell=cell,
                background_results=backgrounds_by_cell_id,
            )
            for cell in detection_result.cells
        )

        return ImageAnalysisResult(
            image_id=image.image_id,
            width_px=image.width_px,
            height_px=image.height_px,
            cells=analyzed_cells,
        )

    def _analyze_cell(
        self,
        *,
        score_map: PixelScoreMap,
        cell: CellDetection,
        background_results: dict[int, LocalBackgroundResult],
    ) -> AnalyzedCell:
        background_result = background_results.get(cell.cell_id)

        if background_result is None:
            raise RuntimeError(
                "Не найден результат построения фона "
                f"для клетки {cell.cell_id}."
            )

        color_analysis = self._cell_color_analyzer.analyze(
            score_map=score_map,
            cell=cell,
            background=background_result.region,
        )

        return AnalyzedCell(
            detection=cell,
            background=background_result,
            color_analysis=color_analysis,
        )