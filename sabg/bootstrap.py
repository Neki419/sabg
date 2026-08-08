from __future__ import annotations

import logging

from sabg.analysis.analyzer import CellColorAnalyzer
from sabg.analysis.pixel_score import PixelScoreCalculator
from sabg.application import AnalysisService
from sabg.background import LocalBackgroundBuilder
from sabg.config.app import AppConfig
from sabg.diagnostic import ImageDiagnosticRenderer
from sabg.image_analysis import ImageAnalysisPipeline
from sabg.image_sources import FolderImageSource
from sabg.model import CellSegmenter
from sabg.observability import (
    configure_logging,
    log_event,
)
from sabg.observability.summaries import summarize_config
from sabg.postprocessing import DetectionPostprocessor
from sabg.sample_analysis import SampleAnalysisPipeline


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

    image_pipeline = ImageAnalysisPipeline(
        segmenter=segmenter,
        detection_postprocessor=detection_postprocessor,
        background_builder=background_builder,
        pixel_score_calculator=pixel_score_calculator,
        cell_color_analyzer=cell_color_analyzer,
        logging_config=config.logging,
    )

    sample_pipeline = SampleAnalysisPipeline(
        image_pipeline=image_pipeline
    )

    folder_source = FolderImageSource(
        config.image_loading
    )

    diagnostic_renderer = ImageDiagnosticRenderer(
        config.visualization
    )

    service = AnalysisService(
        image_pipeline=image_pipeline,
        sample_pipeline=sample_pipeline,
        folder_source=folder_source,
        diagnostic_renderer=diagnostic_renderer,
    )

    log_event(
        logger,
        logging.INFO,
        "application.build.completed",
    )

    return service
