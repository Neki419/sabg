"""Последовательная обработка набора изображений."""

from .config import (
    BatchProcessingConfig,
    BatchResultFormat,
    DiagnosticsMode,
)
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
    "BatchResultFormat",
    "BatchResultWriter",
    "DiagnosticsMode",
    "ImageAnalysisTask",
    "ImageFolderNotFoundError",
    "ImageTaskOutcome",
    "NoImagesFoundError",
    "TaskStatus",
    "collect_folder_tasks",
]
