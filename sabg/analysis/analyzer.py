from __future__ import annotations

from sabg.background.models import LocalBackgroundRegion
from sabg.postprocessing.models import CellDetection

from .config import CellColorAnalysisConfig
from .dominance import DominanceCalculator
from .models import CellColorAnalysis, CellColorAnalysisStatus, PixelScoreMap
from .pixel_score import PixelScoreCalculator


class CellColorAnalyzer:
    """Выполняет цветовой анализ одной клетки."""

    def __init__(
        self,
        config: CellColorAnalysisConfig,
    ) -> None:
        self._pixel_score_calculator = PixelScoreCalculator(
            config.pixel_score
        )
        self._dominance_calculator = DominanceCalculator(
            config.dominance
        )

    def analyze(
        self,
        *,
        score_map: PixelScoreMap,
        cell: CellDetection,
        background: LocalBackgroundRegion | None,
    ) -> CellColorAnalysis:

        cell_dominance = (
            self._dominance_calculator.calculate_region(
                score_map,
                cell.analysis_mask,
            )
        )

        if background is None:
            return CellColorAnalysis(
                cell_id=cell.cell_id,
                status=(
                    CellColorAnalysisStatus.BACKGROUND_UNAVAILABLE
                ),
                cell=cell_dominance,
                background=None,
                absolute_excess=None,
                relative_dominance=None,
            )

        background_dominance = (
            self._dominance_calculator.calculate_region(
                score_map,
                background.mask,
            )
        )

        absolute_excess, relative_dominance = (
            self._dominance_calculator.calculate_relative(
                cell_dominance=cell_dominance.dominance,
                background_dominance=(
                    background_dominance.dominance
                ),
            )
        )

        return CellColorAnalysis(
            cell_id=cell.cell_id,
            status=CellColorAnalysisStatus.COMPLETE,
            cell=cell_dominance,
            background=background_dominance,
            absolute_excess=absolute_excess,
            relative_dominance=relative_dominance,
        )