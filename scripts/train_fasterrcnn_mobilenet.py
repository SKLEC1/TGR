from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SRC = PROJECT_ROOT / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from models.fasterrcnn_mobilenet import build_model
from evaluation.dense_coco_metrics import dense_coco_metrics


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CocoTileDataset(Dataset):
    def __init__(self, image_root: Path, annotations: Path, *, train: bool) -> None:
        self.image_root = image_root
        self.coco = COCO(str(annotations))
        self.ids = sorted(self.coco.getImgIds())
        operations: list[torch.nn.Module] = [v2.ToImage()]
        if train:
            operations.append(v2.RandomHorizontalFlip(p=0.5))
        operations.extend(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.SanitizeBoundingBoxes(),
                v2.ToPureTensor(),
            ]
        )
        self.transforms = v2.Compose(operations)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_id = self.ids[index]
        image_record = self.coco.loadImgs(image_id)[0]
        with Image.open(self.image_root / image_record["file_name"]) as source:
            image = source.convert("RGB")
        annotations = self.coco.loadAnns(self.coco.getAnnIds(imgIds=image_id, iscrowd=None))
        boxes = torch.tensor(
            [
                [box[0], box[1], box[0] + box[2], box[1] + box[3]]
                for box in (annotation["bbox"] for annotation in annotations)
            ],
            dtype=torch.float32,
        ).reshape(-1, 4)
        boxes = tv_tensors.BoundingBoxes(
            boxes,
            format=tv_tensors.BoundingBoxFormat.XYXY,
            canvas_size=(int(image_record["height"]), int(image_record["width"])),
        )
        target = {
            "boxes": boxes,
            "labels": torch.tensor([annotation["category_id"] for annotation in annotations], dtype=torch.int64),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "area": torch.tensor([annotation["area"] for annotation in annotations], dtype=torch.float32),
            "iscrowd": torch.tensor([annotation.get("iscrowd", 0) for annotation in annotations], dtype=torch.int64),
        }
        image, target = self.transforms(image, target)
        # Faster R-CNN resizes internally and returns detections in the input
        # image coordinates. Keep validation inputs at their original size.
        widths_heights = target["boxes"][:, 2:] - target["boxes"][:, :2]
        target["area"] = widths_heights.prod(dim=1)
        target["iscrowd"] = torch.zeros(len(target["boxes"]), dtype=torch.int64)
        return image, target


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    return tuple(zip(*batch))


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    data_loader: DataLoader,
    coco_ground_truth: COCO,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    predictions: list[dict[str, object]] = []
    image_ids: list[int] = []
    for batch_index, (images, targets) in enumerate(data_loader, start=1):
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for target, output in zip(targets, outputs):
            image_id = int(target["image_id"].item())
            image_ids.append(image_id)
            boxes = output["boxes"].detach().cpu().clone()
            boxes[:, 2:] -= boxes[:, :2]
            for box, score, label in zip(
                boxes.tolist(),
                output["scores"].detach().cpu().tolist(),
                output["labels"].detach().cpu().tolist(),
            ):
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": box,
                        "score": float(score),
                    }
                )
        if batch_index % 100 == 0:
            print(f"Validation batches: {batch_index}/{len(data_loader)}", flush=True)

    if not predictions:
        return {"ap50_95": 0.0, "ap50": 0.0, "ap75": 0.0, "ap_small": 0.0}
    coco_detections = coco_ground_truth.loadRes(predictions)
    evaluator = COCOeval(coco_ground_truth, coco_detections, "bbox")
    evaluator.params.imgIds = sorted(set(image_ids))
    evaluator.params.maxDets = [100, 300, 1000]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return dense_coco_metrics(evaluator)


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    epoch: int,
    metrics: dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    state: dict[str, object] = {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "epoch": epoch,
        "metrics": metrics,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
