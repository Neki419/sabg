from __future__ import annotations

import logging

from sabg.analysis.analyzer import CellColorAnalyzer
from sabg.analysis.pixel_score import PixelScoreCalculator
from sabg.application import AnalysisService
from sabg.background import LocalBackgroundBuilder
from sabg.batch_processing import BatchAnalysisRunner
from sabg.config.app import AppConfig
from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageDiagnosticRenderer,
)
from sabg.model import CellSegmenter
from sabg.observability import (
    configure_logging,
    log_event,
)
from sabg.observability.summaries import summarize_config
from sabg.postprocessing import DetectionPostprocessor


def build_application(
    config: AppConfig,
) -> AnalysisService:
    """
    Собирает полностью настроенное приложение SABG.

    Здесь создаются тяжёлые зависимости: модель, анализаторы и runner-ы.
    Остальной код получает уже готовый AnalysisService.
    """
    configure_logging(config.logging)
    logger = logging.getLogger(__name__)

    log_event(
        logger,
        logging.INFO,
        "application.build.started",
        config=summarize_config(config),
    )

    segmenter = CellSegmenter(
        model_config=config.model,
        runtime_config=config.runtime,
    )

    detection_postprocessor = DetectionPostprocessor(
        config.postprocessing
    )

    background_builder = LocalBackgroundBuilder(
        config.background
    )

    pixel_score_calculator = PixelScoreCalculator(
        config.analysis.pixel_score
    )

    cell_color_analyzer = CellColorAnalyzer(
        config.analysis
    )

    diagnostic_renderer = ImageDiagnosticRenderer(
        config.visualization
    )

    image_pipeline = ImageAnalysisPipeline(
        segmenter=segmenter,
        detection_postprocessor=detection_postprocessor,
        background_builder=background_builder,
        pixel_score_calculator=pixel_score_calculator,
        cell_color_analyzer=cell_color_analyzer,
        diagnostic_renderer=diagnostic_renderer,
        logging_config=config.logging,
    )

    # Batch runner переиспользует тот же pipeline одной картинки.
    batch_runner = BatchAnalysisRunner(
        image_pipeline=image_pipeline,
        config=config.batch_processing,
    )

    service = AnalysisService(
        image_pipeline=image_pipeline,
        batch_runner=batch_runner,
        diagnostic_enabled=config.diagnostics.enabled,
    )

    log_event(
        logger,
        logging.INFO,
        "application.build.completed",
    )

    return service
