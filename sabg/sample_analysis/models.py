from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sabg.image_analysis import ImageAnalysisResult


@dataclass(frozen=True)
class SampleDescriptor:
    """
    Описание одного биологического образца.

    В текущей предметной модели один образец соответствует
    одной окрашенной чашке. Все его изображения относятся
    к одной клеточной линии, пассажу и условию.
    """

    sample_id: str
    cell_line: str
    passage: int
    condition: str

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id не должен быть пустым.")

        if not self.cell_line.strip():
            raise ValueError("cell_line не должен быть пустым.")

        if self.passage < 0:
            raise ValueError(
                "passage не должен быть отрицательным."
            )

        if not self.condition.strip():
            raise ValueError("condition не должен быть пустым.")


@dataclass(frozen=True)
class SampleAnalysisResult:
    """
    Полный результат анализа одного образца.

    images сохраняет отдельный результат каждого изображения.
    Модель ничего не усредняет и не смешивает между изображениями.
    """

    sample: SampleDescriptor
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