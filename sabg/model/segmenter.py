from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor

from sabg.observability.events import log_event
from sabg.runtime import RuntimeConfig

from .builder import build_mask_rcnn
from .config import ModelConfig
from .models import RawImagePrediction


class CellSegmenter:
    """Запускает Mask R-CNN для распознавания клеток."""

    def __init__(
        self,
        model_config: ModelConfig,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self._logger = logging.getLogger(__name__)
        runtime = runtime_config or model_config.runtime
        self._device = torch.device(runtime.device)
        log_event(
            self._logger,
            logging.INFO,
            "model.initialization.started",
            device=str(self._device),
            model_config=_summarize_config(model_config),
            runtime_config=_summarize_config(runtime),
        )

        self._model = build_mask_rcnn(model_config.architecture)

        self._load_weights(model_config)
        self._model.to(self._device)
        self._model.eval()

        log_event(
            self._logger,
            logging.INFO,
            "model.initialization.completed",
            device=str(self._device),
        )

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
        log_event(
            self._logger,
            logging.INFO,
            "model.weights.download.started",
            repository_id=config.weights.repository_id,
            filename=config.weights.filename,
        )

        weights_path = hf_hub_download(
            repo_id=config.weights.repository_id,
            filename=config.weights.filename,
        )

        log_event(
            self._logger,
            logging.INFO,
            "model.weights.download.completed",
            weights_path=weights_path,
        )

        state_dict = torch.load(
            weights_path,
            map_location=self._device,
            weights_only=True,
        )

        self._model.load_state_dict(state_dict)

        log_event(
            self._logger,
            logging.INFO,
            "model.weights.loaded",
            weights_path=weights_path,
            device=str(self._device),
        )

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


def _summarize_config(config: object) -> object:
    if hasattr(config, "model_dump"):
        return config.model_dump(mode="json")

    return {}
