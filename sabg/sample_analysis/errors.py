from __future__ import annotations


class SampleAnalysisError(RuntimeError):
    """Ошибка организации анализа одного образца."""


class EmptySampleError(SampleAnalysisError):
    """Образец не содержит ни одного изображения."""


class DuplicateImageIdError(SampleAnalysisError):
    """Внутри одного образца повторяется image_id."""

    def __init__(
        self,
        *,
        sample_id: str,
        image_id: str,
    ) -> None:
        self.sample_id = sample_id
        self.image_id = image_id

        super().__init__(
            f"Образец {sample_id!r} содержит несколько "
            f"изображений с image_id={image_id!r}."
        )