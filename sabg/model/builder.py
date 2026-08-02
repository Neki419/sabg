from __future__ import annotations

from torchvision.models.detection import MaskRCNN, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import (
    MaskRCNNHeads,
    MaskRCNNPredictor,
)
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead

from .config import ModelArchitectureConfig


def build_mask_rcnn(
    config: ModelArchitectureConfig,
) -> MaskRCNN:
    """Строит Mask R-CNN, совместимую с обученными весами."""
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
    )

    _replace_box_predictor(model, config)
    _replace_anchor_generator(model, config)
    _replace_mask_head(model, config)

    return model


def _replace_box_predictor(
    model: MaskRCNN,
    config: ModelArchitectureConfig,
) -> None:
    input_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        input_features,
        config.num_classes,
    )


def _replace_anchor_generator(
    model: MaskRCNN,
    config: ModelArchitectureConfig,
) -> None:
    aspect_ratios = tuple(
        config.anchor_aspect_ratios
        for _ in config.anchor_sizes
    )

    anchor_generator = AnchorGenerator(
        sizes=config.anchor_sizes,
        aspect_ratios=aspect_ratios,
    )

    anchors_per_location = anchor_generator.num_anchors_per_location()

    if len(set(anchors_per_location)) != 1:
        raise ValueError(
            "Текущий RPNHead требует одинакового количества "
            "якорей на каждом уровне FPN."
        )

    model.rpn.anchor_generator = anchor_generator
    model.rpn.head = RPNHead(
        model.backbone.out_channels,
        anchors_per_location[0],
    )


def _replace_mask_head(
    model: MaskRCNN,
    config: ModelArchitectureConfig,
) -> None:
    input_channels = model.backbone.out_channels
    output_channels = config.mask_hidden_channels[-1]

    model.roi_heads.mask_head = MaskRCNNHeads(
        input_channels,
        list(config.mask_hidden_channels),
        dilation=config.mask_dilation,
    )

    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        output_channels,
        output_channels,
        config.num_classes,
    )