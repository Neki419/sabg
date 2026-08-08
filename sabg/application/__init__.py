"""
Пользовательские сценарии обычного и диагностического анализа.
"""

from .models import (
    ImageDiagnosticResult,
    SampleDiagnosticResult,
    SampleImageDiagnosticResult,
)
from .service import AnalysisService

__all__ = [
    "AnalysisService",
    "ImageDiagnosticResult",
    "SampleDiagnosticResult",
    "SampleImageDiagnosticResult",
]