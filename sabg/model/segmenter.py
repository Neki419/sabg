from __future__ import annotations

from collections.abc import Sequence

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor

from .builder import build_mask_rcnn
from .config import ModelConfig
from .models import RawImagePrediction


class CellSegmenter:
    """Запускает Mask R-CNN для распознавания клеток."""

    def __init__(
        self,
        model_config: ModelConfig,
    ) -> None:
        self._device = torch.device(model_config.runtime.device)
        self._model = build_mask_rcnn(model_config.architecture)

        self._load_weights(model_config)
        self._model.to(self._device)
        self._model.eval()

    @torch.inference_mode()
    def predict(
        self,
        images: Sequence[Tensor],
    ) -> tuple[RawImagePrediction, ...]:
        """
        Выполняет распознавание набора изображений.

        Каждое изображение должно иметь форму [C, H, W]
        и значения каналов в диапазоне [0, 1].
        """
        device_images = [
            image.to(self._device)
            for image in images
        ]

        predictions = self._model(device_images)

        return tuple(
            self._convert_prediction(prediction)
            for prediction in predictions
        )

    def _load_weights(self, config: ModelConfig) -> None:
        weights_path = hf_hub_download(
            repo_id=config.weights.repository_id,
            filename=config.weights.filename,
        )

        state_dict = torch.load(
            weights_path,
            map_location=self._device,
            weights_only=True,
        )

        self._model.load_state_dict(state_dict)

    @staticmethod
    def _convert_prediction(
        prediction: dict[str, Tensor],
    ) -> RawImagePrediction:
        return RawImagePrediction(
            boxes=prediction["boxes"],
            labels=prediction["labels"],
            scores=prediction["scores"],
            mask_probabilities=prediction["masks"][:, 0],
        )