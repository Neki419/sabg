from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


@dataclass(frozen=True)
class ImageAnalysisTask:
    """
    Задание анализа одного файла изображения.

    task_id должен быть стабильным между запусками: по нему работает
    skip_completed и связываются строки results.jsonl с исходными файлами.
    """

    # Стабильный идентификатор, обычно путь относительно корневой папки.
    task_id: str

    # Абсолютный или рабочий путь к файлу, который надо прочитать.
    image_path: Path

    # Путь относительно batch-корня; используется для task_id и имён файлов.
    relative_path: Path

    # Первая подпапка под корнем. Например, линия/чашка/группа.
    group_id: str | None = None


class TaskStatus(StrEnum):
    """Итог обработки одного задания."""

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ImageTaskOutcome:
    """
    Лёгкий результат выполнения одного задания.

    Outcome не содержит маски, изображения и диагностику, чтобы внешний код
    мог безопасно итерироваться по тысячам результатов.
    """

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
