from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def xywh_to_xyxy(boxes: list[list[float]]) -> np.ndarray:
    if not boxes:
        return np.empty((0, 4), dtype=np.float64)
    array = np.asarray(boxes, dtype=np.float64)
    converted = array.copy()
    converted[:, 2] = array[:, 0] + array[:, 2]
    converted[:, 3] = array[:, 1] + array[:, 3]
    return converted


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float64)
    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_wh = np.clip(bottom_right - top_left, 0, None)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0, None) * np.clip(
        boxes1[:, 3] - boxes1[:, 1], 0, None
    )
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0, None) * np.clip(
        boxes2[:, 3] - boxes2[:, 1], 0, None
    )
    union = area1[:, None] + area2[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def greedy_match_flags(
    prediction_boxes: np.ndarray, prediction_scores: np.ndarray, ground_truth_boxes: np.ndarray, iou: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-prediction_scores, kind="stable")
    sorted_boxes = prediction_boxes[order]
    sorted_scores = prediction_scores[order]
    true_positive = np.zeros(len(order), dtype=bool)
    used_ground_truth = np.zeros(len(ground_truth_boxes), dtype=bool)
    overlaps = box_iou(sorted_boxes, ground_truth_boxes)
    if len(ground_truth_boxes) == 0:
        return sorted_scores, true_positive, order
    eligible_predictions = np.flatnonzero(np.max(overlaps, axis=1) >= iou)
    for prediction_index in eligible_predictions:
        if used_ground_truth.all():
            break
        available_iou = np.where(used_ground_truth, -1.0, overlaps[prediction_index])
        ground_truth_index = int(np.argmax(available_iou))
        if available_iou[ground_truth_index] >= iou:
            true_positive[prediction_index] = True
            used_ground_truth[ground_truth_index] = True
    return sorted_scores, true_positive, order


def safe_correlation(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(observed) < 2 or np.std(observed) == 0 or np.std(predicted) == 0:
        return None
    return float(np.corrcoef(observed, predicted)[0, 1])


def aggregate_at_threshold(
    per_image: list[dict[str, object]], threshold: float, selected_ids: set[int] | None = None
) -> dict[str, float | int | None]:
    chosen = (
        per_image
        if selected_ids is None
        else [item for item in per_image if int(item["image_id"]) in selected_ids]
    )
    true_positive = 0
    false_positive = 0
    ground_truth_count = 0
    observed_counts: list[int] = []
    predicted_counts: list[int] = []
    for item in chosen:
        scores = item["scores"]
        matches = item["true_positive"]
        assert isinstance(scores, np.ndarray)
        assert isinstance(matches, np.ndarray)
        keep = scores >= threshold
        true_positive += int(matches[keep].sum())
        false_positive += int(keep.sum() - matches[keep].sum())
        count = int(item["ground_truth_count"])
        ground_truth_count += count
        observed_counts.append(count)
        predicted_counts.append(int(keep.sum()))
    false_negative = ground_truth_count - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / ground_truth_count if ground_truth_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    observed = np.asarray(observed_counts, dtype=np.float64)
    predicted = np.asarray(predicted_counts, dtype=np.float64)
    errors = predicted - observed
    return {
        "images": len(chosen),
        "ground_truth_objects": ground_truth_count,
        "predicted_objects": int(predicted.sum()),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "count_mae": float(np.mean(np.abs(errors))) if len(errors) else 0.0,
        "count_rmse": float(np.sqrt(np.mean(errors**2))) if len(errors) else 0.0,
        "count_bias": float(np.mean(errors)) if len(errors) else 0.0,
        "count_nmae": (
            float(np.sum(np.abs(errors)) / np.sum(observed)) if np.sum(observed) else None
        ),
        "count_pearson_r": safe_correlation(observed, predicted),
    }


def run_coco_eval(
    ground_truth: COCO, detections: COCO, image_ids: list[int]
) -> dict[str, float]:
    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = [1]
    evaluator.params.maxDets = [100, 300, 1000]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    precision = evaluator.eval["precision"]  # IoU, recall, category, area, maxDet
    recall = evaluator.eval["recall"]  # IoU, category, area, maxDet

    def mean_valid(values: np.ndarray) -> float:
        valid = values[values > -1]
        return float(np.mean(valid)) if valid.size else -1.0

    area = {label: index for index, label in enumerate(evaluator.params.areaRngLbl)}
    max_det = {value: index for index, value in enumerate(evaluator.params.maxDets)}
    iou50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    iou75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    return {
        "ap50_95_max100": mean_valid(precision[:, :, :, area["all"], max_det[100]]),
        "ap50_95_max1000": mean_valid(precision[:, :, :, area["all"], max_det[1000]]),
        "ap50_max1000": mean_valid(precision[iou50, :, :, area["all"], max_det[1000]]),
        "ap75_max1000": mean_valid(precision[iou75, :, :, area["all"], max_det[1000]]),
        "ap_small_max1000": mean_valid(precision[:, :, :, area["small"], max_det[1000]]),
        "ap_medium_max1000": mean_valid(precision[:, :, :, area["medium"], max_det[1000]]),
        "ap_large_max1000": mean_valid(precision[:, :, :, area["large"], max_det[1000]]),
        "ar_max100": mean_valid(recall[:, :, area["all"], max_det[100]]),
        "ar_max300": mean_valid(recall[:, :, area["all"], max_det[300]]),
        "ar_max1000": mean_valid(recall[:, :, area["all"], max_det[1000]]),
        "ar_small_max1000": mean_valid(recall[:, :, area["small"], max_det[1000]]),
        "ar_medium_max1000": mean_valid(recall[:, :, area["medium"], max_det[1000]]),
        "ar_large_max1000": mean_valid(recall[:, :, area["large"], max_det[1000]]),
    }


def load_detections(ground_truth: COCO, predictions: list[dict]) -> COCO:
    if predictions:
        return ground_truth.loadRes(predictions)
    # An empty detector output is a valid zero-recall result. pycocotools'
    # loadRes([]) indexes its first annotation, so construct its empty COCO
    # counterpart explicitly instead of aborting a recoverable training run.
    detections = COCO()
    detections.dataset = {
        'images': ground_truth.dataset['images'],
        'categories': ground_truth.dataset['categories'],
        'annotations': [],
    }
    detections.createIndex()
    return detections


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate original-image detections with high-density COCO and count metrics."
    )
    parser.add_argument("--coco-gt", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--select-threshold",
        action="store_true",
        help="Select the F1-maximizing confidence threshold; use on validation only.",
    )
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument(
        "--matching-confidence-floor",
        type=float,
        default=0.01,
        help="Ignore lower scores only for threshold/F1 matching; COCO AP still uses every prediction.",
    )
    parser.add_argument("--image-limit", type=int, default=0)
    parser.add_argument(
        "--skip-density-coco",
        action="store_true",
        help="Screening shortcut; threshold/count stratification is still computed.",
    )
    args = parser.parse_args()

    if (args.threshold is None) == (not args.select_threshold):
        raise ValueError("Specify exactly one of --threshold or --select-threshold")
    if args.threshold is not None and args.threshold < args.matching_confidence_floor:
        raise ValueError("Provided threshold is below --matching-confidence-floor")
    args.output.mkdir(parents=True, exist_ok=True)
    ground_truth_data = json.loads(args.coco_gt.read_text(encoding="utf-8"))
    prediction_data = json.loads(args.predictions.read_text(encoding="utf-8"))
    image_records = sorted(ground_truth_data["images"], key=lambda item: int(item["id"]))
    if args.image_limit > 0:
        image_records = image_records[: args.image_limit]
    image_ids = [int(item["id"]) for item in image_records]
    selected_id_set = set(image_ids)

    annotations_by_image: dict[int, list[list[float]]] = defaultdict(list)
    for annotation in ground_truth_data["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id in selected_id_set:
            annotations_by_image[image_id].append(annotation["bbox"])
    predictions_by_image: dict[int, list[dict[str, object]]] = defaultdict(list)
    for prediction in prediction_data:
        image_id = int(prediction["image_id"])
        if image_id in selected_id_set:
            predictions_by_image[image_id].append(prediction)

    per_image: list[dict[str, object]] = []
    for image_record in image_records:
        image_id = int(image_record["id"])
        gt_boxes = xywh_to_xyxy(annotations_by_image[image_id])
        image_predictions = [
            prediction
            for prediction in predictions_by_image[image_id]
            if float(prediction["score"]) >= args.matching_confidence_floor
        ]
        prediction_boxes = xywh_to_xyxy(
            [prediction["bbox"] for prediction in image_predictions]
        )
        prediction_scores = np.asarray(
            [float(prediction["score"]) for prediction in image_predictions], dtype=np.float64
        )
        sorted_scores, true_positive, _ = greedy_match_flags(
            prediction_boxes, prediction_scores, gt_boxes, args.match_iou
        )
        per_image.append(
            {
                "image_id": image_id,
                "density_group": image_record.get("density_group", "unknown"),
                "ground_truth_count": len(gt_boxes),
                "scores": sorted_scores,
                "true_positive": true_positive,
            }
        )

    sweep_rows: list[dict[str, float | int | None]] = []
    thresholds = np.round(
        np.arange(args.matching_confidence_floor, 0.951, 0.005), 3
    )
    for threshold in thresholds:
        row = aggregate_at_threshold(per_image, float(threshold))
        row = {"threshold": float(threshold), **row}
        sweep_rows.append(row)
    if args.select_threshold:
        best = max(
            sweep_rows,
            key=lambda item: (
                float(item["f1"]),
                float(item["precision"]),
                float(item["threshold"]),
            ),
        )
        threshold = float(best["threshold"])
        threshold_source = "validation_f1_selection"
    else:
        assert args.threshold is not None
        threshold = args.threshold
        threshold_source = "provided_locked_threshold"

    overall_threshold_metrics = aggregate_at_threshold(per_image, threshold)
    density_metrics: dict[str, dict[str, float | int | None]] = {}
    density_image_ids: dict[str, list[int]] = defaultdict(list)
    for image_record in image_records:
        density_image_ids[str(image_record.get("density_group", "unknown"))].append(
            int(image_record["id"])
        )
    for density, ids in sorted(density_image_ids.items()):
        density_metrics[density] = aggregate_at_threshold(per_image, threshold, set(ids))

    per_image_metric_path = args.output / "per-image-metrics.jsonl"
    with per_image_metric_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in per_image:
            scores = item["scores"]
            matches = item["true_positive"]
            assert isinstance(scores, np.ndarray)
            assert isinstance(matches, np.ndarray)
            keep = scores >= threshold
            true_positive = int(matches[keep].sum())
            predicted_count = int(keep.sum())
            ground_truth_count = int(item["ground_truth_count"])
            handle.write(
                json.dumps(
                    {
                        "image_id": int(item["image_id"]),
                        "density_group": item["density_group"],
                        "ground_truth_count": ground_truth_count,
                        "predicted_count": predicted_count,
                        "count_error": predicted_count - ground_truth_count,
                        "true_positive": true_positive,
                        "false_positive": predicted_count - true_positive,
                        "false_negative": ground_truth_count - true_positive,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    ground_truth = COCO(str(args.coco_gt))
    filtered_predictions = [
        prediction for prediction in prediction_data if int(prediction["image_id"]) in selected_id_set
    ]
    detections = load_detections(ground_truth, filtered_predictions)
    coco_overall = run_coco_eval(ground_truth, detections, image_ids)
    coco_by_density = (
        {}
        if args.skip_density_coco
        else {
            density: run_coco_eval(ground_truth, detections, ids)
            for density, ids in sorted(density_image_ids.items())
        }
    )

    sweep_path = args.output / "threshold-sweep.csv"
    with sweep_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    metrics = {
        "coco_gt": str(args.coco_gt),
        "predictions": str(args.predictions),
        "images": len(image_ids),
        "confidence_threshold": threshold,
        "confidence_threshold_source": threshold_source,
        "matching_iou": args.match_iou,
        "matching_confidence_floor": args.matching_confidence_floor,
        "per_image_metrics": str(per_image_metric_path),
        "coco_max_detections": [100, 300, 1000],
        "coco": coco_overall,
        "threshold_metrics": overall_threshold_metrics,
        "by_density": {
            density: {
                "coco": coco_by_density.get(density),
                "threshold_metrics": density_metrics[density],
            }
            for density in sorted(density_metrics)
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
