"""Детерминированные предсказания без сети и весов модели."""

import cv2
import numpy as np
import torch


def sample_image():
    return np.random.default_rng(42).integers(0, 256, (100, 140, 3), dtype=np.uint8)


def write_sample_image(path):
    ok, encoded = cv2.imencode(path.suffix, sample_image())
    if not ok:
        raise RuntimeError(f"Не удалось создать тестовое изображение {path}")
    path.write_bytes(encoded.tobytes())


class FakeModel:
    weights_sha256 = "synthetic-1"

    def __init__(self):
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        masks = torch.zeros(2, 1, *image.shape[:2])
        masks[0, 0, 15:55, 15:55] = 1
        masks[1, 0, 40:90, 65:110] = 1
        return {
            "boxes": torch.tensor([[15, 15, 55, 55], [65, 40, 110, 90]], dtype=torch.float),
            "masks": masks,
            "labels": torch.tensor([1, 1]),
            "scores": torch.tensor([0.95, 0.9]),
        }
