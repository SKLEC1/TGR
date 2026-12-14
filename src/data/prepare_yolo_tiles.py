from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


VALID_SPLITS = ("train", "val", "test")


def load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_valid_boxes(xml_path: Path, width: int, height: int) -> tuple[list[tuple[float, ...]], int]:
    root = ET.parse(xml_path).getroot()
    xml_width = int(float(root.findtext("size/width", "0")))
    xml_height = int(float(root.findtext("size/height", "0")))
    if (xml_width, xml_height) != (width, height):
        raise ValueError(
            f"Annotation/image dimensions differ for {xml_path}: "
            f"xml={(xml_width, xml_height)}, image={(width, height)}"
        )

    boxes: list[tuple[float, ...]] = []
    invalid = 0
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().casefold()
        if name != "whitefly":
            raise ValueError(f"Unexpected class {name!r} in {xml_path}")
        box = obj.find("bndbox")
        if box is None:
            invalid += 1
            continue
        coordinates = tuple(
            float(box.findtext(key, "nan")) for key in ("xmin", "ymin", "xmax", "ymax")
        )
        xmin, ymin, xmax, ymax = coordinates
        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            invalid += 1
            continue
        boxes.append(coordinates)
    return boxes, invalid


def axis_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def select_records(
    records: list[dict[str, object]], splits: set[str], max_sources_per_stratum: int
) -> list[dict[str, object]]:
    usable = [record for record in records if str(record.get("split")) in splits]
    if max_sources_per_stratum <= 0:
        return usable

    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for record in usable:
        key = (
            str(record["split"]),
            str(record["density_group"]),
            str(record["orientation"]),
        )
        grouped[key].append(record)
    selected: list[dict[str, object]] = []
    for key in sorted(grouped):
        selected.extend(sorted(grouped[key], key=lambda item: str(item["id"]))[:max_sources_per_stratum])
    return sorted(selected, key=lambda item: (str(item["split"]), str(item["id"])))


def labels_for_tile(
    boxes: list[tuple[float, ...]],
    x0: int,
    y0: int,
    crop_width: int,
    crop_height: int,
    min_visible_fraction: float,
) -> tuple[list[str], list[int], list[float]]:
    x1 = x0 + crop_width
    y1 = y0 + crop_height
    labels: list[str] = []
    object_indices: list[int] = []
    visible_fractions: list[float] = []
    for object_index, (xmin, ymin, xmax, ymax) in enumerate(boxes):
        center_x = (xmin + xmax) / 2.0
        center_y = (ymin + ymax) / 2.0
        if not (x0 <= center_x < x1 and y0 <= center_y < y1):
            continue
        clipped_xmin = max(xmin, x0)
        clipped_ymin = max(ymin, y0)
        clipped_xmax = min(xmax, x1)
        clipped_ymax = min(ymax, y1)
        original_area = (xmax - xmin) * (ymax - ymin)
        visible_area = max(0.0, clipped_xmax - clipped_xmin) * max(0.0, clipped_ymax - clipped_ymin)
        visible_fraction = visible_area / original_area
        if visible_fraction < min_visible_fraction:
            continue
        tile_xmin = clipped_xmin - x0
        tile_ymin = clipped_ymin - y0
        tile_xmax = clipped_xmax - x0
        tile_ymax = clipped_ymax - y0
        normalized_center_x = (tile_xmin + tile_xmax) / (2.0 * crop_width)
        normalized_center_y = (tile_ymin + tile_ymax) / (2.0 * crop_height)
        normalized_width = (tile_xmax - tile_xmin) / crop_width
        normalized_height = (tile_ymax - tile_ymin) / crop_height
        labels.append(
            "0 "
            f"{normalized_center_x:.8f} {normalized_center_y:.8f} "
            f"{normalized_width:.8f} {normalized_height:.8f}"
        )
        object_indices.append(object_index)
        visible_fractions.append(visible_fraction)
    return labels, object_indices, visible_fractions


def percentile(values: list[int], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a leakage-safe YOLO tile derivative from the locked image-level split."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/cassava_whitefly_v3/Cassava Whitefly Dataset"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data/manifests/split-v1.jsonl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--min-visible-fraction", type=float, default=0.50)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--splits", nargs="+", choices=VALID_SPLITS, default=list(VALID_SPLITS))
    parser.add_argument(
        "--max-sources-per-stratum",
        type=int,
        default=0,
        help="For smoke tests only: cap each split/density/orientation source stratum; 0 keeps all.",
    )
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()

    if args.tile_size <= 0:
        raise ValueError("tile-size must be positive")
    if not 0 <= args.overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if not 0 < args.min_visible_fraction <= 1:
        raise ValueError("min-visible-fraction must be in (0, 1]")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("jpeg-quality must be in [1, 100]")

    splits = set(args.splits)
    records = select_records(load_jsonl(args.split_manifest), splits, args.max_sources_per_stratum)
    if not records:
        raise RuntimeError("No source images selected")

    for split in sorted(splits):
        if not args.index_only:
            (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
            (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    tile_manifest_path = args.output / "tile-manifest.jsonl"
    images_by_split: Counter[str] = Counter()
    tiles_by_split: Counter[str] = Counter()
    labels_by_split: Counter[str] = Counter()
    negatives_by_split: Counter[str] = Counter()
    invalid_by_split: Counter[str] = Counter()
    density_tiles: Counter[str] = Counter()
    tile_counts: list[int] = []
    source_occurrences: dict[str, Counter[int]] = {}

    with tile_manifest_path.open("w", encoding="utf-8", newline="\n") as manifest_handle:
        for source_position, record in enumerate(records, start=1):
            split = str(record["split"])
            width = int(record["width"])
            height = int(record["height"])
            image_path = args.raw_root / str(record["image_rel"])
            xml_path = args.raw_root / str(record["annotation_rel"])
            boxes, invalid = parse_valid_boxes(xml_path, width, height)
            invalid_by_split[split] += invalid
            images_by_split[split] += 1
            safe_source_id = str(record["id"]).replace("/", "__").replace("\\", "__")
            x_starts = axis_starts(width, args.tile_size, args.overlap)
            y_starts = axis_starts(height, args.tile_size, args.overlap)
            occurrence_counter: Counter[int] = Counter()
            source_occurrences[str(record["id"])] = occurrence_counter

            source_image = None if args.index_only else Image.open(image_path).convert("RGB")
            try:
                for y0 in y_starts:
                    for x0 in x_starts:
                        crop_width = min(args.tile_size, width - x0)
                        crop_height = min(args.tile_size, height - y0)
                        tile_id = (
                            f"{safe_source_id}__s{args.tile_size}__"
                            f"x{x0:04d}_y{y0:04d}"
                        )
                        labels, object_indices, visible_fractions = labels_for_tile(
                            boxes,
                            x0,
                            y0,
                            crop_width,
                            crop_height,
                            args.min_visible_fraction,
                        )
                        occurrence_counter.update(object_indices)
                        tile_record = {
                            "tile_id": tile_id,
                            "source_id": record["id"],
                            "source_image_rel": record["image_rel"],
                            "split": split,
                            "density_group": record["density_group"],
                            "orientation": record["orientation"],
                            "source_width": width,
                            "source_height": height,
                            "source_object_count": len(boxes),
                            "x0": x0,
                            "y0": y0,
                            "x1": x0 + crop_width,
                            "y1": y0 + crop_height,
                            "tile_width": crop_width,
                            "tile_height": crop_height,
                            "tile_object_count": len(labels),
                            "object_indices": object_indices,
                            "mean_visible_fraction": (
                                round(sum(visible_fractions) / len(visible_fractions), 6)
                                if visible_fractions
                                else None
                            ),
                        }
                        manifest_handle.write(json.dumps(tile_record, ensure_ascii=False) + "\n")

                        if not args.index_only:
                            assert source_image is not None
                            destination_image = args.output / "images" / split / f"{tile_id}.jpg"
                            destination_label = args.output / "labels" / split / f"{tile_id}.txt"
                            if not destination_image.exists():
                                crop = source_image.crop(
                                    (x0, y0, x0 + crop_width, y0 + crop_height)
                                )
                                crop.save(
                                    destination_image,
                                    format="JPEG",
                                    quality=args.jpeg_quality,
                                    subsampling=0,
                                    optimize=False,
                                )
                            destination_label.write_text(
                                "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
                            )

                        tiles_by_split[split] += 1
                        labels_by_split[split] += len(labels)
                        density_tiles[f"{split}|{record['density_group']}"] += 1
                        tile_counts.append(len(labels))
                        if not labels:
                            negatives_by_split[split] += 1
            finally:
                if source_image is not None:
                    source_image.close()
            if source_position % 100 == 0 or source_position == len(records):
                print(f"Prepared {source_position}/{len(records)} source images", flush=True)

    occurrence_values = [
        count for counts in source_occurrences.values() for count in counts.values()
    ]
    missing_source_objects = sum(
        int(record["valid_object_count"]) - len(source_occurrences[str(record["id"])])
        for record in records
    )
    dataset_yaml = "\n".join(
        [
            f"path: {args.output.as_posix()}",
            "train: images/train" if "train" in splits else "train: []",
            "val: images/val" if "val" in splits else "val: []",
            "test: images/test" if "test" in splits else "test: []",
            "",
            "names:",
            "  0: whitefly",
            "",
        ]
    )
    (args.output / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8", newline="\n")
    report = {
        "dataset": "Cassava Whitefly Dataset v3 / fixed YOLO tiles",
        "raw_root": str(args.raw_root),
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": file_sha256(args.split_manifest),
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "stride": int(round(args.tile_size * (1.0 - args.overlap))),
        "box_assignment": "center-in-tile, clipped to tile boundary",
        "min_visible_fraction": args.min_visible_fraction,
        "jpeg_quality": args.jpeg_quality,
        "index_only": args.index_only,
        "max_sources_per_stratum": args.max_sources_per_stratum,
        "source_images": {split: images_by_split[split] for split in sorted(splits)},
        "tiles": {split: tiles_by_split[split] for split in sorted(splits)},
        "tile_labels": {split: labels_by_split[split] for split in sorted(splits)},
        "negative_tiles": {split: negatives_by_split[split] for split in sorted(splits)},
        "omitted_invalid_source_boxes": {
            split: invalid_by_split[split] for split in sorted(splits)
        },
        "tiles_by_split_density": dict(sorted(density_tiles.items())),
        "tile_object_count": {
            "min": min(tile_counts),
            "median": percentile(tile_counts, 0.5),
            "p95": percentile(tile_counts, 0.95),
            "max": max(tile_counts),
        },
        "source_object_tile_occurrences": {
            "min": min(occurrence_values) if occurrence_values else 0,
            "median": percentile(occurrence_values, 0.5),
            "p95": percentile(occurrence_values, 0.95),
            "max": max(occurrence_values) if occurrence_values else 0,
            "mean": (
                round(sum(occurrence_values) / len(occurrence_values), 6)
                if occurrence_values
                else 0
            ),
        },
        "missing_source_objects": missing_source_objects,
    }
    (args.output / "conversion-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
