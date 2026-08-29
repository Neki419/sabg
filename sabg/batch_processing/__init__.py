"""Последовательная обработка набора изображений."""

from .config import BatchProcessingConfig, DiagnosticsMode
from .errors import (
    BatchProcessingError,
    ImageFolderNotFoundError,
    NoImagesFoundError,
)
from .folder_tasks import collect_folder_tasks
from .models import ImageAnalysisTask, ImageTaskOutcome, TaskStatus
from .runner import BatchAnalysisRunner
from .writer import BatchResultWriter

__all__ = [
    "BatchAnalysisRunner",
    "BatchProcessingError",
    "BatchProcessingConfig",
    "BatchResultWriter",
    "DiagnosticsMode",
    "ImageAnalysisTask",
    "ImageFolderNotFoundError",
    "ImageTaskOutcome",
    "NoImagesFoundError",
    "TaskStatus",
    "collect_folder_tasks",
]
