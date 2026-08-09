"""
Анализ одного изображения.

Модуль выполняет сегментацию клеток, построение локального фона
и расчёт цветового доминирования.
"""

from .models import (
    AnalyzedCell,
    ImageAnalysisResult,
    ImageInput,
)
from .diagnostic import (
    DiagnosticsConfig,
    ImageDiagnostic,
    VisualizationConfig,
)
from .diagnostic.renderer import ImageDiagnosticRenderer
from .pipeline import ImageAnalysisPipeline

__all__ = [
    "AnalyzedCell",
    "DiagnosticsConfig",
    "ImageDiagnostic",
    "ImageDiagnosticRenderer",
    "ImageAnalysisPipeline",
    "ImageAnalysisResult",
    "ImageInput",
    "VisualizationConfig",
]
