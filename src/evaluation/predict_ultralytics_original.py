from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from collections import defaultdict

# Custom project layers must also unpickle in the independent validation CLI.
# This changes module lookup only, not image processing or detection settings.
PROJECT_MODULE_DIRECTORY = Path(__file__).resolve().parents[2] / 'scripts'
if str(PROJECT_MODULE_DIRECTORY) not in sys.path:
    sys.path.append(str(PROJECT_MODULE_DIRECTORY))

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, nms


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def axis_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def cross_tile_nms(
    boxes: torch.Tensor, scores: torch.Tensor, tile_indices: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """Suppress cross-tile duplicates while retaining distinct same-tile detections."""
    order = scores.argsort(descending=True)
    kept: list[torch.Tensor] = []
    while order.numel() > 0:
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        overlaps = box_iou(boxes[current].unsqueeze(0), boxes[remaining]).squeeze(0)
        different_tile = tile_indices[remaining] != tile_indices[current]
        suppress = (overlaps > iou_threshold) & different_tile
        order = remaining[~suppress]
    return torch.stack(kept) if kept else torch.empty((0,), dtype=torch.long, device=boxes.device)


def apply_internal_edge_penalty(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    tile_indices: torch.Tensor,
    tile_rectangles: list[tuple[int, int, int, int]],
    image_width: int,
    image_height: int,
    edge_margin: float,
    edge_score_floor: float,
) -> torch.Tensor:
    if edge_margin <= 0 or len(boxes) == 0:
        return scores
    rectangles = torch.tensor(tile_rectangles, dtype=boxes.dtype, device=boxes.device)
    selected = rectangles[tile_indices]
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    infinity = torch.full_like(center_x, float("inf"))
    distances = torch.stack(
        [
            torch.where(selected[:, 0] > 0, center_x - selected[:, 0], infinity),
            torch.where(selected[:, 1] > 0, center_y - selected[:, 1], infinity),
            torch.where(selected[:, 2] < image_width, selected[:, 2] - center_x, infinity),
            torch.where(selected[:, 3] < image_height, selected[:, 3] - center_y, infinity),
        ],
        dim=1,
    )
    reliability = (distances.min(dim=1).values / edge_margin).clamp(0.0, 1.0)
    multiplier = edge_score_floor + (1.0 - edge_score_floor) * reliability
    return scores * multiplier


def predict_batch(
    model: object,
    images: list[np.ndarray],
    offsets: list[tuple[int, int]],
    tile_indices: list[int],
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    device: str,
    backend: str = "ultralytics",
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    if backend != "ultralytics":
        predictions = model.predict(images, conf=conf, iou=iou, max_det=max_det)
        all_boxes: list[torch.Tensor] = []
        all_scores: list[torch.Tensor] = []
        all_tile_indices: list[torch.Tensor] = []
        for (boxes, scores), (offset_x, offset_y), tile_index in zip(
            predictions, offsets, tile_indices
        ):
            if len(boxes) == 0:
                continue
            boxes = boxes.clone()
            boxes[:, [0, 2]] += offset_x
            boxes[:, [1, 3]] += offset_y
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_tile_indices.append(
                torch.full(
                    (len(boxes),), tile_index, dtype=torch.int64, device=boxes.device
                )
            )
        return all_boxes, all_scores, all_tile_indices

    results = model.predict(
        source=images,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        verbose=False,
        stream=False,
    )
    all_boxes: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    all_tile_indices: list[torch.Tensor] = []
    for result, (offset_x, offset_y), tile_index in zip(results, offsets, tile_indices):
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.detach()
        boxes[:, [0, 2]] += offset_x
        boxes[:, [1, 3]] += offset_y
        all_boxes.append(boxes)
        all_scores.append(result.boxes.conf.detach())
        all_tile_indices.append(
            torch.full(
                (len(result.boxes),), tile_index, dtype=torch.int64, device=boxes.device
            )
        )
    return all_boxes, all_scores, all_tile_indices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full-frame or sliced detector inference on original-resolution images."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("ultralytics", "yolov5_v7", "torchvision_frcnn", "rtdetr_v1"),
        default="ultralytics",
        help="Inference implementation. The default preserves prior run behavior.",
    )
    parser.add_argument(
        "--yolov5-repo",
        type=Path,
        default=Path("third_party/yolov5"),
        help="Pinned official repository used only with --backend yolov5_v7.",
    )
    parser.add_argument(
        "--rtdetr-repo",
        type=Path,
        default=Path("third_party/rtdetr/rtdetr_pytorch"),
        help="Pinned official repository used only with --backend rtdetr_v1.",
    )
    parser.add_argument(
        "--rtdetr-config",
        type=Path,
        default=Path("configs/models/rtdetr_r18_cassava.yaml"),
        help="Project configuration used only with --backend rtdetr_v1.",
    )
    parser.add_argument("--coco-gt", type=Path, required=True)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/cassava_whitefly_v3/Cassava Whitefly Dataset"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "sliced", "selected"), required=True)
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="Tile-selection JSONL produced by make_tile_selections.py.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--merge-iou", type=float, default=0.50)
    parser.add_argument(
        "--merge-method", choices=("nms", "cross_tile_nms", "none"), default="nms"
    )
    parser.add_argument("--edge-margin", type=float, default=0.0)
    parser.add_argument("--edge-score-floor", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=700)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not 0 <= args.overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if (args.mode == "selected") != (args.selection_manifest is not None):
        raise ValueError("--selection-manifest is required only when --mode selected")
    args.output.mkdir(parents=True, exist_ok=True)

    coco = json.loads(args.coco_gt.read_text(encoding="utf-8"))
    images = sorted(coco["images"], key=lambda item: int(item["id"]))
    if args.limit > 0:
        images = images[: args.limit]
    selected_tiles_by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    if args.selection_manifest is not None:
        with args.selection_manifest.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                tile = json.loads(line)
                if bool(tile.get("selected")):
                    selected_tiles_by_source[str(tile["source_id"])].append(tile)
        for tiles in selected_tiles_by_source.values():
            tiles.sort(key=lambda item: (int(item.get("selection_rank") or 0), str(item["tile_id"])))
    if args.backend == "ultralytics":
        from ultralytics import YOLO

        model: object = YOLO(str(args.model))
    elif args.backend == "yolov5_v7":
        from yolov5_v7_backend import YoloV5V7Backend

        model = YoloV5V7Backend(
            args.model, args.yolov5_repo, args.device, args.imgsz
        )
    elif args.backend == "torchvision_frcnn":
        from torchvision_frcnn_backend import TorchvisionFasterRCNNBackend

        model = TorchvisionFasterRCNNBackend(args.model, args.device)
    else:
        from rtdetr_v1_backend import RTDetrV1Backend

        model = RTDetrV1Backend(
            args.model, args.rtdetr_repo, args.rtdetr_config, args.device, args.imgsz
        )

    warmup = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    for _ in range(2):
        if args.backend == "ultralytics":
            model.predict(
                source=warmup,
                imgsz=args.imgsz,
                conf=args.conf,
                max_det=args.max_det,
                device=args.device,
                verbose=False,
            )
        else:
            model.predict([warmup], conf=args.conf, iou=args.iou, max_det=args.max_det)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    predictions: list[dict[str, object]] = []
    timings_ms: list[float] = []
    tile_counts: list[int] = []
    raw_detection_counts: list[int] = []
    merged_detection_counts: list[int] = []
    per_image_path = args.output / "per-image.jsonl"
    wall_started = time.perf_counter()
    with per_image_path.open("w", encoding="utf-8", newline="\n") as per_image_handle:
        for position, image_record in enumerate(images, start=1):
            image_path = args.raw_root / str(image_record["file_name"])
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(image_path)
            height, width = image.shape[:2]
            if (width, height) != (int(image_record["width"]), int(image_record["height"])):
                raise ValueError(f"Unexpected image dimensions for {image_path}")

            if args.mode == "full":
                crops = [image]
                offsets = [(0, 0)]
                tile_indices = [0]
                tile_rectangles = [(0, 0, width, height)]
            elif args.mode == "sliced":
                crops = []
                offsets = []
                tile_indices = []
                tile_rectangles = []
                tile_index = 0
                for y0 in axis_starts(height, args.tile_size, args.overlap):
                    for x0 in axis_starts(width, args.tile_size, args.overlap):
                        x1 = min(width, x0 + args.tile_size)
                        y1 = min(height, y0 + args.tile_size)
                        crops.append(image[y0:y1, x0:x1].copy())
                        offsets.append((x0, y0))
                        tile_indices.append(tile_index)
                        tile_rectangles.append((x0, y0, x1, y1))
                        tile_index += 1
            else:
                source_id = str(image_record.get("source_id"))
                selected_tiles = selected_tiles_by_source.get(source_id, [])
                if not selected_tiles:
                    raise RuntimeError(f"No selected tiles for source image {source_id}")
                crops = []
                offsets = []
                tile_indices = []
                tile_rectangles = []
                for tile_index, tile in enumerate(selected_tiles):
                    x0, y0, x1, y1 = (
                        int(tile[key]) for key in ("x0", "y0", "x1", "y1")
                    )
                    crops.append(image[y0:y1, x0:x1].copy())
                    offsets.append((x0, y0))
                    tile_indices.append(tile_index)
                    tile_rectangles.append((x0, y0, x1, y1))

            torch.cuda.synchronize()
            inference_started = time.perf_counter()
            box_parts: list[torch.Tensor] = []
            score_parts: list[torch.Tensor] = []
            tile_index_parts: list[torch.Tensor] = []
            for batch_start in range(0, len(crops), args.batch):
                batch_end = batch_start + args.batch
                batch_boxes, batch_scores, batch_tile_indices = predict_batch(
                    model,
                    crops[batch_start:batch_end],
                    offsets[batch_start:batch_end],
                    tile_indices[batch_start:batch_end],
                    args.imgsz,
                    args.conf,
                    args.iou,
                    args.max_det,
                    args.device,
                    args.backend,
                )
                box_parts.extend(batch_boxes)
                score_parts.extend(batch_scores)
                tile_index_parts.extend(batch_tile_indices)

            if box_parts:
                boxes = torch.cat(box_parts, dim=0)
                scores = torch.cat(score_parts, dim=0)
                source_tiles = torch.cat(tile_index_parts, dim=0)
                boxes[:, [0, 2]].clamp_(0, width)
                boxes[:, [1, 3]].clamp_(0, height)
                valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                boxes = boxes[valid]
                scores = scores[valid]
                source_tiles = source_tiles[valid]
                raw_count = len(boxes)
                if args.mode in {"sliced", "selected"}:
                    scores = apply_internal_edge_penalty(
                        boxes,
                        scores,
                        source_tiles,
                        tile_rectangles,
                        width,
                        height,
                        args.edge_margin,
                        args.edge_score_floor,
                    )
                    if args.merge_method == "nms":
                        keep = nms(boxes, scores, args.merge_iou)
                    elif args.merge_method == "cross_tile_nms":
                        keep = cross_tile_nms(boxes, scores, source_tiles, args.merge_iou)
                    else:
                        keep = torch.arange(len(boxes), device=boxes.device)
                    boxes = boxes[keep]
                    scores = scores[keep]
                    source_tiles = source_tiles[keep]
            else:
                boxes = torch.empty((0, 4), device="cuda")
                scores = torch.empty((0,), device="cuda")
                source_tiles = torch.empty((0,), dtype=torch.int64, device="cuda")
                raw_count = 0
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - inference_started) * 1000.0

            boxes_cpu = boxes.detach().cpu().tolist()
            scores_cpu = scores.detach().cpu().tolist()
            tiles_cpu = source_tiles.detach().cpu().tolist()
            for box, score, source_tile in zip(boxes_cpu, scores_cpu, tiles_cpu):
                xmin, ymin, xmax, ymax = box
                predictions.append(
                    {
                        "image_id": int(image_record["id"]),
                        "category_id": 1,
                        "bbox": [xmin, ymin, xmax - xmin, ymax - ymin],
                        "score": score,
                        "source_tile": int(source_tile),
                    }
                )
            timings_ms.append(elapsed_ms)
            tile_counts.append(len(crops))
            raw_detection_counts.append(raw_count)
            merged_detection_counts.append(len(boxes_cpu))
            per_image_handle.write(
                json.dumps(
                    {
                        "image_id": int(image_record["id"]),
                        "source_id": image_record.get("source_id"),
                        "density_group": image_record.get("density_group"),
                        "image_width": width,
                        "image_height": height,
                        "tiles_evaluated": len(crops),
                        "tile_rectangles": tile_rectangles,
                        "raw_detections": raw_count,
                        "merged_detections": len(boxes_cpu),
                        "inference_ms": round(elapsed_ms, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if position % 25 == 0 or position == len(images):
                print(f"Predicted {position}/{len(images)} original images", flush=True)

    wall_seconds = time.perf_counter() - wall_started
    predictions_path = args.output / "predictions.json"
    predictions_path.write_text(
        json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metadata = {
        "model": str(args.model),
        "model_sha256": file_sha256(args.model),
        "backend": args.backend,
        "backend_repository": (
            str(args.yolov5_repo)
            if args.backend == "yolov5_v7"
            else str(args.rtdetr_repo) if args.backend == "rtdetr_v1" else None
        ),
        "backend_config": str(args.rtdetr_config) if args.backend == "rtdetr_v1" else None,
        "coco_gt": str(args.coco_gt),
        "coco_gt_sha256": file_sha256(args.coco_gt),
        "mode": args.mode,
        "imgsz": args.imgsz,
        "tile_size": args.tile_size if args.mode in {"sliced", "selected"} else None,
        "overlap": args.overlap if args.mode == "sliced" else None,
        "selection_manifest": str(args.selection_manifest) if args.selection_manifest else None,
        "selection_manifest_sha256": (
            file_sha256(args.selection_manifest) if args.selection_manifest else None
        ),
        "batch": args.batch,
        "confidence_floor": args.conf,
        "model_iou": args.iou,
        "merge_iou": args.merge_iou if args.mode in {"sliced", "selected"} else None,
        "merge_method": args.merge_method if args.mode in {"sliced", "selected"} else None,
        "edge_margin": args.edge_margin if args.mode in {"sliced", "selected"} else None,
        "edge_score_floor": (
            args.edge_score_floor if args.mode in {"sliced", "selected"} else None
        ),
        "max_det_per_forward": args.max_det,
        "images": len(images),
        "detector_forwards": sum(tile_counts),
        "predictions": len(predictions),
        "wall_seconds": round(wall_seconds, 6),
        "latency_ms": {
            "mean": round(sum(timings_ms) / len(timings_ms), 4),
            "median": round(percentile(timings_ms, 0.5), 4),
            "p95": round(percentile(timings_ms, 0.95), 4),
        },
        "tiles_per_image_mean": round(sum(tile_counts) / len(tile_counts), 4),
        "raw_detections_mean": round(sum(raw_detection_counts) / len(raw_detection_counts), 4),
        "merged_detections_mean": round(
            sum(merged_detection_counts) / len(merged_detection_counts), 4
        ),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    (args.output / "run-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
