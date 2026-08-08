from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone

from sabg.image_analysis.models import ImageInput
from sabg.image_analysis.pipeline import ImageAnalysisPipeline

from .errors import (
    DuplicateImageIdError,
    EmptySampleError,
)
from .models import (
    SampleAnalysisResult,
    SampleInfo,
)


class SampleAnalysisPipeline:
    """
    Анализирует все изображения одного биологического образца.

    Изображения обрабатываются в переданном порядке.
    Результаты сохраняются отдельно и не агрегируются.
    """

    def __init__(
        self,
        image_pipeline: ImageAnalysisPipeline,
    ) -> None:
        self._image_pipeline = image_pipeline

    def analyze(
        self,
        *,
        sample_id: str,
        images: Iterable[ImageInput],
        sample_info: SampleInfo | None = None,
        analyzed_at: datetime | None = None,
    ) -> SampleAnalysisResult:
        self._validate_sample_id(sample_id)

        analysis_time = (
            analyzed_at
            if analyzed_at is not None
            else datetime.now(timezone.utc)
        )

        image_results = []
        encountered_image_ids: set[str] = set()

        for image in images:
            self._validate_unique_image_id(
                sample_id=sample_id,
                image=image,
                encountered_image_ids=encountered_image_ids,
            )

            image_result = self._image_pipeline.run(image)

            image_results.append(image_result)
            encountered_image_ids.add(image.image_id)

        if not image_results:
            raise EmptySampleError(
                f"Образец {sample_id!r} "
                "не содержит изображений."
            )

        return SampleAnalysisResult(
            sample_id=sample_id,
            sample_info=sample_info,
            analyzed_at=analysis_time,
            images=tuple(image_results),
        )

    @staticmethod
    def _validate_sample_id(sample_id: str) -> None:
        if not sample_id.strip():
            raise ValueError("sample_id не должен быть пустым.")

    @staticmethod
    def _validate_unique_image_id(
        *,
        sample_id: str,
        image: ImageInput,
        encountered_image_ids: set[str],
    ) -> None:
        if image.image_id in encountered_image_ids:
            raise DuplicateImageIdError(
                sample_id=sample_id,
                image_id=image.image_id,
            )
