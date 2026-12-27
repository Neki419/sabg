"""Данные одной клетки и одного снимка. Маски хранятся в координатах снимка."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, MetricsConfig


@dataclass(frozen=True)
class RegionMetrics:
    total_pixel_count: int
    positive_pixel_count: int
    positive_area_fraction: float
    mean_positive_score: float
    dominance: float


@dataclass(frozen=True)
class CellMetrics:
    cell: RegionMetrics
    background: RegionMetrics | None
    absolute_excess: float | None
    relative_dominance: float | None

    @property
    def cell_dominance(self) -> float:
        return self.cell.dominance

    @property
    def background_dominance(self) -> float | None:
        return self.background.dominance if self.background else None

    @property
    def positive_area_fraction(self) -> float:
        return self.cell.positive_area_fraction

    @property
    def mean_positive_score(self) -> float:
        return self.cell.mean_positive_score


@dataclass(eq=False)
class Cell:
    id: int
    confidence: float
    box: tuple[float, float, float, float]
    mask: np.ndarray = field(repr=False)
    analysis_mask: np.ndarray = field(repr=False)
    class_label: int = 1
    background_mask: np.ndarray | None = field(default=None, repr=False)
    background_status: str = "not_calculated"
    background_candidate_pixel_count: int | None = None
    background_coverage_ratio: float | None = None
    metrics: CellMetrics | None = None

    @property
    def area(self) -> int:
        """Площадь области измерения после удаления края, в пикселях."""
        return int(self.analysis_mask.sum())


@dataclass(eq=False)
class ImageResult:
    image_id: str
    image: np.ndarray = field(repr=False)
    cells: list[Cell] = field(repr=False)
    score_map: np.ndarray = field(repr=False)
    config: Config = field(repr=False)
    rejected: dict[str, int] = field(default_factory=dict)
    model_info: dict = field(default_factory=dict)
    source_path: Path | None = None

    @property
    def cell_count(self) -> int:
        return len(self.cells)

    def get_cell(self, cell_id: int) -> Cell:
        for cell in self.cells:
            if cell.id == cell_id:
                return cell
        raise KeyError(f"В {self.image_id} нет клетки {cell_id}")

    @property
    def summary(self) -> dict:
        values = [
            c.metrics.relative_dominance
            for c in self.cells
            if c.metrics is not None and c.metrics.relative_dominance is not None
        ]
        height, width = self.image.shape[:2]
        return {
            "image_id": self.image_id,
            "width_px": width,
            "height_px": height,
            "cell_count": self.cell_count,
            "measured_cell_count": len(values),
            "mean_relative_dominance": float(np.mean(values)) if values else None,
            "rejected_count": sum(self.rejected.values()),
        }

    def recalculate(self, metrics: MetricsConfig | None = None) -> "ImageResult":
        """Пересчитать сигнал с прежними масками. Исходные числа остаются доступны."""
        from .metrics import recalculate

        return recalculate(self, metrics)

    def to_dataframe(self) -> pd.DataFrame:
        from .export import CELL_COLUMNS, cell_record

        return pd.DataFrame(
            [cell_record(self.image_id, cell) for cell in self.cells], columns=CELL_COLUMNS
        )

    def render(self, view: str = "all", **options) -> np.ndarray:
        from .visualization import render

        return render(self, view, **options)

    def show(self, view: str = "all", **options):
        from .visualization import show

        return show(self, view, **options)

    def save(self, output: str | Path):
        """Сохранить один снимок в тех же форматах, что и папку."""
        from .export import save_image_result

        return save_image_result(self, Path(output))
