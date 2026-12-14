from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_label(
    line: str, *, width: int, height: int, category_id: int
) -> dict[str, object]:
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"Expected five YOLO fields, received {len(fields)}: {line!r}")
    class_id, center_x, center_y, box_width, box_height = map(float, fields)
    if class_id != 0:
        raise ValueError(f"Only whitefly class 0 is supported, received {class_id}")
    if not all(0.0 <= value <= 1.0 for value in (center_x, center_y, box_width, box_height)):
        raise ValueError(f"Normalized YOLO coordinate is outside [0, 1]: {line!r}")

    left = max(0.0, (center_x - box_width / 2.0) * width)
    top = max(0.0, (center_y - box_height / 2.0) * height)
    right = min(float(width), (center_x + box_width / 2.0) * width)
    bottom = min(float(height), (center_y + box_height / 2.0) * height)
    converted_width = right - left
    converted_height = bottom - top
    if converted_width <= 0 or converted_height <= 0:
        raise ValueError(f"Degenerate converted box: {line!r}")
    return {
        "category_id": category_id,
        "bbox": [left, top, converted_width, converted_height],
        "area": converted_width * converted_height,
        "iscrowd": 0,
    }


def export_split(dataset_root: Path, output_dir: Path, split: str, category_id: int) -> dict[str, object]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing image or label directory for split {split}")

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    annotation_id = 1
    negative_images = 0
    for image_id, image_path in enumerate(image_paths, start=1):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        with Image.open(image_path) as image:
            width, height = image.size
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            negative_images += 1
        for line in lines:
            annotation = parse_yolo_label(
                line, width=width, height=height, category_id=category_id
            )
            annotation.update({"id": annotation_id, "image_id": image_id})
            annotations.append(annotation)
            annotation_id += 1

    payload = {
        "info": {
            "description": "Cassava Whitefly Dataset v3 deterministic 1280-pixel tile view",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": category_id, "name": "whitefly", "supercategory": "pest"}],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"instances_{split}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "split": split,
        "images": len(images),
        "negative_images": negative_images,
        "annotations": len(annotations),
        "category_id": category_id,
        "output": str(output_path),
        "sha256": file_sha256(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an isolated YOLO tile view to COCO JSON.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--splits", nargs="+", default=("train", "val"))
    parser.add_argument("--category-id", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    raw_root = (args.project_root / "data" / "raw").resolve()
    if dataset_root == raw_root or raw_root in dataset_root.parents:
        raise ValueError(f"Refusing to export directly from immutable raw data: {dataset_root}")
    reports = [
        export_split(dataset_root, dataset_root / "annotations", split, args.category_id)
        for split in args.splits
    ]
    report_path = dataset_root / "annotations" / "export-report.json"
    report_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
