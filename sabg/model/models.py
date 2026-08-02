from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RawImagePrediction:
    """
    Сырой результат Mask R-CNN для одного изображения.

    Все поля содержат одинаковое количество обнаруженных объектов.
    """

    boxes: torch.Tensor
    labels: torch.Tensor
    scores: torch.Tensor
    mask_probabilities: torch.Tensor

    def __len__(self) -> int:
        return self.scores.shape[0]