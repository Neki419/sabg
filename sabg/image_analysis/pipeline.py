from __future__ import annotations

import logging
from dataclasses import replace

from sabg.analysis import (
    CellColorAnalyzer,
    PixelScoreCalculator,
    PixelScoreMap,
)
from sabg.background import (
    LocalBackgroundBuilder,
    LocalBackgroundResult,
)
from sabg.model import CellSegmenter
from sabg.observability.config import LoggingConfig
from sabg.observability.context import logging_context
from sabg.observability.events import log_event
from sabg.observability.summaries import (
    summarize_background_results,
    summarize_cells,
    summarize_detection_result,
    summarize_raw_prediction,
)
from sabg.observability.timing import timed_stage
from sabg.postprocessing import (
    CellDetection,
    DetectionPostprocessor,
)

from .diagnostic.renderer import ImageDiagnosticRenderer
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
        diagnostic_renderer: ImageDiagnosticRenderer,
        logging_config: LoggingConfig | None = None,
    ) -> None:
        self._segmenter = segmenter
        self._detection_postprocessor = detection_postprocessor
        self._background_builder = background_builder
        self._pixel_score_calculator = pixel_score_calculator
        self._cell_color_analyzer = cell_color_analyzer
        self._diagnostic_renderer = diagnostic_renderer
        self._logging_config = logging_config or LoggingConfig()
        self._logger = logging.getLogger(__name__)

    def run(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool = False,
    ) -> ImageAnalysisResult:
        """Анализирует изображение и при необходимости строит диагностику."""
        return self._calculate(
            image,
            include_diagnostic=include_diagnostic,
        )

    def _calculate(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool,
    ) -> ImageAnalysisResult:
        with logging_context(image_id=image.image_id):
            return self._calculate_with_logging(
                image,
                include_diagnostic=include_diagnostic,
            )

    def _calculate_with_logging(
        self,
        image: ImageInput,
        *,
        include_diagnostic: bool,
    ) -> ImageAnalysisResult:
        timings_ms: dict[str, float] = {}

        log_event(
            self._logger,
            logging.INFO,
            "image.analysis.started",
            width_px=image.width_px,
            height_px=image.height_px,
        )

        try:
            with timed_stage(timings_ms, "preprocessing"):
                image_tensor = prepare_model_input(image)

            with timed_stage(timings_ms, "model_inference"):
                raw_prediction = self._segmenter.predict(
                    (image_tensor,)
                )[0]

            raw_summary = summarize_raw_prediction(
                raw_prediction
            )

            self._log_stage_event(
                "model.inference.completed",
                duration_ms=timings_ms["model_inference"],
                **raw_summary,
            )

            with timed_stage(timings_ms, "postprocessing"):
                detection_result = (
                    self._detection_postprocessor.process(
                        raw_prediction
                    )
                )

            detection_summary = summarize_detection_result(
                detection_result
            )

            self._log_stage_event(
                "postprocessing.completed",
                duration_ms=timings_ms["postprocessing"],
                **detection_summary,
            )

            self._maybe_log_rejection_warning(
                raw_detection_count=raw_summary[
                    "raw_detection_count"
                ],
                accepted_cell_count=len(detection_result.cells),
                rejected_by_reason=(
                    detection_result
                    .statistics
                    .rejected_by_reason
                ),
            )

            with timed_stage(timings_ms, "pixel_score"):
                score_map = (
                    self._pixel_score_calculator.calculate(
                        image.pixels_rgb
                    )
                )

            self._log_stage_event(
                "pixel_score.completed",
                duration_ms=timings_ms["pixel_score"],
                width_px=image.width_px,
                height_px=image.height_px,
            )

            if detection_result.is_empty:
                log_event(
                    self._logger,
                    logging.WARNING,
                    "image.no_cells_detected",
                    raw_detection_count=raw_summary[
                        "raw_detection_count"
                    ],
                    rejected_by_reason=(
                        detection_result
                        .statistics
                        .rejected_by_reason
                    ),
                )

                result = ImageAnalysisResult(
                    image_id=image.image_id,
                    width_px=image.width_px,
                    height_px=image.height_px,
                    cells=(),
                )

                result = self._with_diagnostic(
                    image=image,
                    result=result,
                    score_map=score_map,
                    include_diagnostic=include_diagnostic,
                    timings_ms=timings_ms,
                )

                self._log_image_completed(
                    result=result,
                    raw_summary=raw_summary,
                    detection_summary=detection_summary,
                    background_summary={},
                    cell_summary=summarize_cells(()),
                    timings_ms=timings_ms,
                )

                return result

            with timed_stage(timings_ms, "background"):
                background_results = self._background_builder.build(
                    detection_result.cells
                )

            background_summary = summarize_background_results(
                background_results
            )

            self._log_stage_event(
                "background.completed",
                duration_ms=timings_ms["background"],
                **background_summary,
            )

            self._maybe_log_background_warning(
                background_summary
            )

            backgrounds_by_cell_id = {
                result.cell_id: result
                for result in background_results
            }

            with timed_stage(timings_ms, "cell_analysis"):
                analyzed_cells = tuple(
                    self._analyze_cell(
                        score_map=score_map,
                        cell=cell,
                        background_results=backgrounds_by_cell_id,
                    )
                    for cell in detection_result.cells
                )

            cell_summary = summarize_cells(analyzed_cells)

            self._log_stage_event(
                "cell_analysis.completed",
                duration_ms=timings_ms["cell_analysis"],
                **cell_summary,
            )

            result = ImageAnalysisResult(
                image_id=image.image_id,
                width_px=image.width_px,
                height_px=image.height_px,
                cells=analyzed_cells,
            )

            result = self._with_diagnostic(
                image=image,
                result=result,
                score_map=score_map,
                include_diagnostic=include_diagnostic,
                timings_ms=timings_ms,
            )

            self._log_image_completed(
                result=result,
                raw_summary=raw_summary,
                detection_summary=detection_summary,
                background_summary=background_summary,
                cell_summary=cell_summary,
                timings_ms=timings_ms,
            )

            return result
        except Exception:
            log_event(
                self._logger,
                logging.ERROR,
                "image.analysis.failed",
                stage_duration_ms=timings_ms,
                exc_info=True,
            )
            raise

    def _with_diagnostic(
        self,
        *,
        image: ImageInput,
        result: ImageAnalysisResult,
        score_map: PixelScoreMap,
        include_diagnostic: bool,
        timings_ms: dict[str, float],
    ) -> ImageAnalysisResult:
        if not include_diagnostic:
            return result

        with timed_stage(timings_ms, "diagnostic"):
            diagnostic = self._diagnostic_renderer.render(
                image=image,
                result=result,
                score_map=score_map,
            )

        self._log_stage_event(
            "image.diagnostic.completed",
            duration_ms=timings_ms["diagnostic"],
            width_px=image.width_px,
            height_px=image.height_px,
        )

        return replace(result, diagnostic=diagnostic)

    def _log_stage_event(
        self,
        event: str,
        **fields: object,
    ) -> None:
        if not self._logging_config.log_stage_statistics:
            return

        log_event(
            self._logger,
            logging.DEBUG,
            event,
            **fields,
        )

    def _log_image_completed(
        self,
        *,
        result: ImageAnalysisResult,
        raw_summary: dict[str, object],
        detection_summary: dict[str, object],
        background_summary: dict[str, object],
        cell_summary: dict[str, object],
        timings_ms: dict[str, float],
    ) -> None:
        duration_ms = round(sum(timings_ms.values()), 3)

        if self._logging_config.log_image_statistics:
            log_event(
                self._logger,
                logging.INFO,
                "image.analysis.completed",
                width_px=result.width_px,
                height_px=result.height_px,
                cell_count=result.cell_count,
                duration_ms=duration_ms,
                raw_detection_count=raw_summary[
                    "raw_detection_count"
                ],
                confidence=raw_summary["confidence"],
                postprocessing=detection_summary,
                background=background_summary,
                color_analysis=cell_summary,
                stage_duration_ms=timings_ms,
            )

        if (
            duration_ms
            >= self._logging_config.slow_image_threshold_ms
        ):
            log_event(
                self._logger,
                logging.WARNING,
                "image.analysis.slow",
                duration_ms=duration_ms,
                threshold_ms=(
                    self._logging_config
                    .slow_image_threshold_ms
                ),
                stage_duration_ms=timings_ms,
            )

    def _maybe_log_rejection_warning(
        self,
        *,
        raw_detection_count: int,
        accepted_cell_count: int,
        rejected_by_reason: object,
    ) -> None:
        if raw_detection_count == 0:
            return

        rejected_count = raw_detection_count - accepted_cell_count
        rejection_ratio = rejected_count / raw_detection_count

        if rejection_ratio < 0.5:
            return

        log_event(
            self._logger,
            logging.WARNING,
            "image.high_rejection_rate",
            raw_detection_count=raw_detection_count,
            accepted_cell_count=accepted_cell_count,
            rejection_ratio=round(rejection_ratio, 6),
            rejected_by_reason=rejected_by_reason,
        )

    def _maybe_log_background_warning(
        self,
        background_summary: dict[str, object],
    ) -> None:
        availability_ratio = background_summary.get(
            "availability_ratio",
            1.0,
        )

        if not isinstance(availability_ratio, int | float):
            return

        if availability_ratio >= 0.8:
            return

        log_event(
            self._logger,
            logging.WARNING,
            "background.low_availability",
            background=background_summary,
        )

    def _analyze_cell(
        self,
        *,
        score_map: PixelScoreMap,
        cell: CellDetection,
        background_results: dict[
            int,
            LocalBackgroundResult,
        ],
    ) -> AnalyzedCell:
        background_result = background_results.get(
            cell.cell_id
        )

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
