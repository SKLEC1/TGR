from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator


def build_model(
    *,
    pretrained: bool,
    image_size: int = 640,
    score_threshold: float = 0.01,
    nms_threshold: float = 0.70,
    max_detections: int = 700,
    anchor_sizes: tuple[int, ...] | list[int] | None = None,
) -> torch.nn.Module:
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=image_size,
        max_size=image_size,
        box_score_thresh=score_threshold,
        box_nms_thresh=nms_threshold,
        box_detections_per_img=max_detections,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    if anchor_sizes is not None:
        sizes = tuple(int(size) for size in anchor_sizes)
        if len(sizes) != 5 or min(sizes) <= 0 or sorted(sizes) != list(sizes):
            raise ValueError('Expected five positive ascending anchor sizes; preserve pretrained RPN channel count')
        levels = len(model.rpn.anchor_generator.sizes)
        generator = AnchorGenerator((sizes,) * levels, ((.5, 1., 2.),) * levels)
        if generator.num_anchors_per_location() != model.rpn.anchor_generator.num_anchors_per_location():
            raise ValueError('Anchor configuration changes pretrained RPN output shape')
        model.rpn.anchor_generator = generator
    return model


def load_model(
    checkpoint_path: Path,
    *,
    device: torch.device,
    image_size: int = 640,
    score_threshold: float = 0.01,
    nms_threshold: float = 0.70,
    max_detections: int = 700,
) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model = build_model(
        pretrained=False,
        image_size=image_size,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        max_detections=max_detections,
        anchor_sizes=checkpoint.get('model_config', {}).get('anchor_sizes'),
    )
    model.load_state_dict(state)
    return model.to(device).eval()
