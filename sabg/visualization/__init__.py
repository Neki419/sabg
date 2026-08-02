"""
Диагностическая визуализация результатов анализа изображения.

Модуль создаёт RGB-изображения в памяти и не отвечает
за их сохранение или отображение.
"""

from .config import VisualizationConfig
from .models import ImageDiagnosticVisualization
from .renderer import ImageDiagnosticRenderer

__all__ = [
    "ImageDiagnosticRenderer",
    "ImageDiagnosticVisualization",
    "VisualizationConfig",
]