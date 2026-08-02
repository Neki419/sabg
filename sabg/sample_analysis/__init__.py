"""
Анализ биологического образца, состоящего из одного
или нескольких изображений.

Публичный интерфейс модуля:
    - SampleDescriptor;
    - SampleAnalysisResult;
    - SampleAnalysisPipeline;
    - ошибки организации анализа образца.
"""

from .errors import (
    DuplicateImageIdError,
    EmptySampleError,
    SampleAnalysisError,
)
from .models import (
    SampleAnalysisResult,
    SampleDescriptor,
)
from .pipeline import SampleAnalysisPipeline

__all__ = [
    "DuplicateImageIdError",
    "EmptySampleError",
    "SampleAnalysisError",
    "SampleAnalysisPipeline",
    "SampleAnalysisResult",
    "SampleDescriptor",
]