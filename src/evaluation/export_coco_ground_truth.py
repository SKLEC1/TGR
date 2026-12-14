from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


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


def valid_boxes(xml_path: Path, width: int, height: int) -> tuple[list[list[float]], int]:
    root = ET.parse(xml_path).getroot()
    xml_width = int(float(root.findtext("size/width", "0")))
    xml_height = int(float(root.findtext("size/height", "0")))
    if (xml_width, xml_height) != (width, height):
        raise ValueError(f"Dimension mismatch in {xml_path}")
    boxes: list[list[float]] = []
    invalid = 0
    for obj in root.findall("object"):
        if (obj.findtext("name") or "").strip().casefold() != "whitefly":
            raise ValueError(f"Unexpected class in {xml_path}")
        box = obj.find("bndbox")
        if box is None:
            invalid += 1
            continue
        xmin, ymin, xmax, ymax = [
            float(box.findtext(key, "nan")) for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            invalid += 1
            continue
        boxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
    return boxes, invalid


def main() -> None:
    parser = argparse.ArgumentParser(description="Export locked split annotations as COCO JSON.")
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/coco_gt_v1"),
    )
    parser.add_argument("--splits", nargs="+", choices=VALID_SPLITS, default=["val", "test"])
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(args.split_manifest)
    manifest_hash = file_sha256(args.split_manifest)
    report: dict[str, object] = {
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": manifest_hash,
        "splits": {},
    }

    for split in args.splits:
        selected = sorted(
            (record for record in records if record.get("split") == split),
            key=lambda record: str(record["id"]),
        )
        images: list[dict[str, object]] = []
        annotations: list[dict[str, object]] = []
        invalid_count = 0
        density_counts: Counter[str] = Counter()
        annotation_id = 1
        for image_id, record in enumerate(selected, start=1):
            width = int(record["width"])
            height = int(record["height"])
            boxes, invalid = valid_boxes(
                args.raw_root / str(record["annotation_rel"]), width, height
            )
            invalid_count += invalid
            density_group = str(record["density_group"])
            density_counts[density_group] += 1
            images.append(
                {
                    "id": image_id,
                    "file_name": str(record["image_rel"]).replace("\\", "/"),
                    "width": width,
                    "height": height,
                    "source_id": record["id"],
                    "density_group": density_group,
                    "orientation": record["orientation"],
                    "ground_truth_count": len(boxes),
                    "leakage_group": record["leakage_group"],
                }
            )
            for bbox in boxes:
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

        coco = {
            "info": {
                "description": f"Cassava Whitefly Dataset v3 locked {split} split",
                "version": "1.0",
                "split_manifest_sha256": manifest_hash,
            },
            "licenses": [
                {
                    "id": 1,
                    "name": "CC BY 4.0",
                    "url": "https://creativecommons.org/licenses/by/4.0/",
                }
            ],
            "categories": [{"id": 1, "name": "whitefly", "supercategory": "insect"}],
            "images": images,
            "annotations": annotations,
        }
        output_path = args.output / f"instances_{split}.json"
        output_path.write_text(
            json.dumps(coco, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        split_report = {
            "images": len(images),
            "annotations": len(annotations),
            "omitted_invalid_boxes": invalid_count,
            "density_groups": dict(sorted(density_counts.items())),
            "output": str(output_path),
            "output_sha256": file_sha256(output_path),
        }
        report["splits"][split] = split_report
        print(json.dumps({split: split_report}, ensure_ascii=False), flush=True)

    (args.output / "export-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
