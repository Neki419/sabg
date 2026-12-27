"""Единственное место, где SABG создаёт нейросеть и загружает веса."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead

from .config import ModelConfig


def build_mask_rcnn():
    """Архитектура для опубликованных весов SABG. Два класса вместе с фоном."""
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)

    ratios = (0.25, 0.5, 1.0, 2.0, 4.0)
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=(ratios,) * 5,
    )
    channels = model.backbone.out_channels
    model.rpn.head = RPNHead(channels, len(ratios))
    model.roi_heads.mask_head = MaskRCNNHeads(channels, [256] * 4, dilation=1)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


class Model:
    def __init__(self, config: ModelConfig):
        self.device = config.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        path = Path(hf_hub_download(
            repo_id=config.repository, filename=config.weights, revision=config.revision
        ))
        with path.open("rb") as file:
            self.weights_sha256 = file_digest(file, "sha256").hexdigest()

        self.network = build_mask_rcnn()
        self.network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.network.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> dict[str, torch.Tensor]:
        """RGB uint8 [H, W, 3] → boxes, labels, scores, masks из torchvision."""
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255)
        return self.network([tensor.to(self.device)])[0]
