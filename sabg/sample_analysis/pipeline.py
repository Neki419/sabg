from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from sabg.image_analysis.models import ImageInput
from sabg.image_analysis.pipeline import ImageAnalysisPipeline
from sabg.observability.context import (
    get_log_context,
    logging_context,
)
from sabg.observability.events import log_event
from sabg.observability.summaries import summarize_sample_images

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
        self._logger = logging.getLogger(__name__)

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

        run_id = get_log_context().get("run_id") or str(uuid4())

        with logging_context(
            run_id=run_id,
            sample_id=sample_id,
        ):
            return self._analyze_with_logging(
                sample_id=sample_id,
                sample_info=sample_info,
                images=images,
                analyzed_at=analysis_time,
            )

    def _analyze_with_logging(
        self,
        *,
        sample_id: str,
        sample_info: SampleInfo | None,
        images: Iterable[ImageInput],
        analyzed_at: datetime,
    ) -> SampleAnalysisResult:
        started_at = perf_counter()

        log_event(
            self._logger,
            logging.INFO,
            "sample.analysis.started",
            sample_info=sample_info,
            analyzed_at=analyzed_at.isoformat(),
        )

        image_results = []
        encountered_image_ids: set[str] = set()

        try:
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

            result = SampleAnalysisResult(
                sample_id=sample_id,
                sample_info=sample_info,
                analyzed_at=analyzed_at,
                images=tuple(image_results),
            )

            log_event(
                self._logger,
                logging.INFO,
                "sample.analysis.completed",
                duration_ms=round(
                    (perf_counter() - started_at) * 1000.0,
                    3,
                ),
                **summarize_sample_images(result.images),
            )

            return result
        except Exception:
            log_event(
                self._logger,
                logging.ERROR,
                "sample.analysis.failed",
                duration_ms=round(
                    (perf_counter() - started_at) * 1000.0,
                    3,
                ),
                processed_image_count=len(image_results),
                exc_info=True,
            )
            raise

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
