from __future__ import annotations

import logging

from sabg.analysis.analyzer import CellColorAnalyzer
from sabg.analysis.pixel_score import PixelScoreCalculator
from sabg.application import AnalysisService
from sabg.background import LocalBackgroundBuilder
from sabg.config.app import AppConfig
from sabg.export import ResultExporter
from sabg.image_analysis import (
    ImageAnalysisPipeline,
    ImageDiagnosticRenderer,
)
from sabg.image_sources import FolderImageSource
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
    """Собирает полностью настроенное приложение SABG."""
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

    folder_source = FolderImageSource(
        config.image_loading
    )

    result_exporter = ResultExporter(config.export)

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

    service = AnalysisService(
        image_pipeline=image_pipeline,
        folder_source=folder_source,
        result_exporter=result_exporter,
        diagnostic_enabled=config.diagnostics.enabled,
    )

    log_event(
        logger,
        logging.INFO,
        "application.build.completed",
    )

    return service
