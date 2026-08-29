"""Последовательная обработка набора изображений."""

from .config import BatchProcessingConfig, DiagnosticsMode
from .folder_tasks import collect_folder_tasks
from .models import ImageAnalysisTask, ImageTaskOutcome, TaskStatus
from .runner import BatchAnalysisRunner
from .writer import BatchResultWriter

__all__ = [
    "BatchAnalysisRunner",
    "BatchProcessingConfig",
    "BatchResultWriter",
    "DiagnosticsMode",
    "ImageAnalysisTask",
    "ImageTaskOutcome",
    "TaskStatus",
    "collect_folder_tasks",
]
