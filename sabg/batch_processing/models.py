from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


@dataclass(frozen=True)
class ImageAnalysisTask:
    """Задание анализа одного файла изображения."""

    task_id: str
    image_path: Path
    relative_path: Path
    group_id: str | None = None


class TaskStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ImageTaskOutcome:
    """Лёгкий результат выполнения одного задания."""

    task: ImageAnalysisTask
    status: TaskStatus
    duration_seconds: float
    error: str | None = None

    @classmethod
    def completed(
        cls,
        task: ImageAnalysisTask,
        *,
        duration_seconds: float,
    ) -> ImageTaskOutcome:
        return cls(
            task=task,
            status=TaskStatus.COMPLETED,
            duration_seconds=duration_seconds,
        )

    @classmethod
    def failed(
        cls,
        task: ImageAnalysisTask,
        *,
        duration_seconds: float,
        error: BaseException,
    ) -> ImageTaskOutcome:
        return cls(
            task=task,
            status=TaskStatus.FAILED,
            duration_seconds=duration_seconds,
            error=str(error),
        )

    @classmethod
    def skipped(
        cls,
        task: ImageAnalysisTask,
    ) -> ImageTaskOutcome:
        return cls(
            task=task,
            status=TaskStatus.SKIPPED,
            duration_seconds=0.0,
        )
