"""Native-pixel box regression for already merged P2/P3 detections."""
import cv2
import numpy as np
import torch
from torch import nn


PATCH_SIDE = 24


class LocalBoxRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for channels, stride in [(12, 1), (16, 2), (24, 2), (24, 2)]:
            layers.extend([nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(channels), nn.SiLU()])
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(24 * 3 * 3, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, crops):
        x = crops.permute(0, 3, 1, 2).float() / 255
        return .45 * self.output(self.features(x).flatten(1)).tanh()


def sample_patches(image, boxes):
    """Sample BGR uint8 patches at source-pixel centres for XYXY boxes."""
    centres = (boxes[:, 2:] + boxes[:, :2]) * .5
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.)
    grid = (np.arange(PATCH_SIDE, dtype=np.float32) + .5) / PATCH_SIDE - .5
    footprint = 1.8 * sizes
    xx = centres[:, 0, None, None] + footprint[:, 0, None, None] * grid[None, None, :] - .5
    yy = centres[:, 1, None, None] + footprint[:, 1, None, None] * grid[None, :, None] - .5
    xx, yy = np.broadcast_arrays(xx, yy)
    crops = []
    for start in range(0, len(boxes), 512):
        maps = [np.ascontiguousarray(z[start:start + 512].reshape(-1, PATCH_SIDE), dtype=np.float32)
                for z in (xx, yy)]
        pixels = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        crops.append(pixels.reshape(-1, PATCH_SIDE, PATCH_SIDE, 3))
    return np.concatenate(crops) if crops else np.empty((0, PATCH_SIDE, PATCH_SIDE, 3), np.uint8)


@torch.inference_mode()
def refine_boxes(model, image, boxes, *, half_resolution=False):
    """Return corrected XYXY coordinates in the original order, one per input box."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not len(boxes):
        return boxes.copy()
    height, width = image.shape[:2]
    if half_resolution:
        source = cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        crops = sample_patches(source, boxes * 0.5)
    else:
        crops = sample_patches(image, boxes)
    crops = torch.as_tensor(crops, device=next(model.parameters()).device)
    offsets = []
    for batch in crops.split(128):
        n = len(batch)
        target = 32 if n <= 32 else 128
        if n < target:
            batch = torch.cat([batch, batch.new_zeros((target - n, *batch.shape[1:]))])
        offsets.append(model(batch)[:n])
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.)
    out = boxes + torch.cat(offsets).cpu().numpy() * np.tile(sizes, (1, 2))
    h, w = image.shape[:2]
    out[:, ::2] = out[:, ::2].clip(0, w)
    out[:, 1::2] = out[:, 1::2].clip(0, h)
    invalid = (out[:, 2:] <= out[:, :2]).any(axis=1)
    out[invalid] = boxes[invalid]
    return out
