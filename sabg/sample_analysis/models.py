from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sabg.image_analysis import ImageAnalysisResult


@dataclass(frozen=True)
class SampleInfo:
    """Опциональная биологическая информация об образце."""

    cell_line: str | None = None
    passage: int | None = None
    condition: str | None = None

    def __post_init__(self) -> None:
        if (
            self.cell_line is not None
            and not self.cell_line.strip()
        ):
            raise ValueError("cell_line не должен быть пустым.")

        if (
            self.passage is not None
            and self.passage < 0
        ):
            raise ValueError(
                "passage не должен быть отрицательным."
            )

        if (
            self.condition is not None
            and not self.condition.strip()
        ):
            raise ValueError("condition не должен быть пустым.")


@dataclass(frozen=True)
class SampleAnalysisResult:
    """
    Полный результат анализа одного образца.

    images сохраняет отдельный результат каждого изображения.
    Модель ничего не усредняет и не смешивает между изображениями.
    """

    sample_id: str
    sample_info: SampleInfo | None
    analyzed_at: datetime
    images: tuple[ImageAnalysisResult, ...]

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def cell_count(self) -> int:
        return sum(
            image.cell_count
            for image in self.images
        )

    @property
    def is_empty(self) -> bool:
        """Ни на одном изображении не обнаружено клеток."""
        return self.cell_count == 0

    @property
    def empty_image_count(self) -> int:
        return sum(
            image.is_empty
            for image in self.images
        )
