"""
Диагностическая визуализация результатов анализа изображения.

Модуль создаёт RGB-изображения в памяти и не отвечает
за их сохранение или отображение.
"""

from .config import DiagnosticsConfig, VisualizationConfig
from .models import ImageDiagnostic

__all__ = [
    "DiagnosticsConfig",
    "ImageDiagnostic",
    "VisualizationConfig",
]
