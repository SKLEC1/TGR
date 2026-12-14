from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageStat


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
TIMESTAMP_RE = re.compile(r"^IMG_(\d{8})_(\d{6})(?:_|$)", re.IGNORECASE)


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(image: Image.Image, hash_size: int = 8) -> str:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        bits.extend(
            pixels[offset + column] > pixels[offset + column + 1]
            for column in range(hash_size)
        )
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def parse_timestamp(stem: str) -> datetime | None:
    match = TIMESTAMP_RE.match(stem)
    if not match:
        return None
    return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")


def parse_annotation(path: Path) -> dict[str, int]:
    root = ET.parse(path).getroot()
    width = int(float(root.findtext("size/width", "0")))
    height = int(float(root.findtext("size/height", "0")))
    total = 0
    valid = 0
    invalid = 0
    for obj in root.findall("object"):
        total += 1
        box = obj.find("bndbox")
        if box is None:
            invalid += 1
            continue
        xmin, ymin, xmax, ymax = (
            float(box.findtext(key, "nan")) for key in ("xmin", "ymin", "xmax", "ymax")
        )
        if width > 0 and height > 0 and 0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height:
            valid += 1
        else:
            invalid += 1
    return {
        "xml_width": width,
        "xml_height": height,
        "object_count": total,
        "valid_object_count": valid,
        "invalid_object_count": invalid,
    }


def group_indices(union_find: UnionFind, minimum_size: int = 2) -> list[list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(union_find.parent)):
        grouped[union_find.find(index)].append(index)
    return sorted(
        (indices for indices in grouped.values() if len(indices) >= minimum_size),
        key=lambda indices: (-len(indices), indices[0]),
    )


def assign_capture_sessions(records: list[dict[str, object]], gap_seconds: int) -> None:
    dated = [
        (index, datetime.fromisoformat(str(record["captured_at"])))
        for index, record in enumerate(records)
        if record["captured_at"] is not None
    ]
    dated.sort(key=lambda item: item[1])
    session_number = 0
    previous: datetime | None = None
    for index, captured_at in dated:
        if previous is None or captured_at.date() != previous.date() or (captured_at - previous).total_seconds() > gap_seconds:
            session_number += 1
        records[index]["capture_session"] = f"session_{session_number:04d}"
        previous = captured_at


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an immutable image-level manifest and leakage audit.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw/cassava_whitefly_v3/Cassava Whitefly Dataset"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/images-v3.jsonl"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/manifests/leakage-audit-v3.json"),
    )
    parser.add_argument("--near-hash-distance", type=int, default=2)
    parser.add_argument("--session-gap-seconds", type=int, default=300)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    image_paths = sorted(
        path
        for path in args.root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    records: list[dict[str, object]] = []
    for position, image_path in enumerate(image_paths, start=1):
        relative = image_path.relative_to(args.root)
        density = next((part for part in relative.parts if part.endswith("_abundance")), "unknown")
        annotation_path = image_path.parent.parent / "annotation" / f"{image_path.stem}.xml"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation for {image_path}: {annotation_path}")
        annotation = parse_annotation(annotation_path)
        captured_at = parse_timestamp(image_path.stem)
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            thumbnail = image.convert("L")
            thumbnail.thumbnail((128, 128), Image.Resampling.LANCZOS)
            statistics = ImageStat.Stat(thumbnail)
            dhash = difference_hash(image)
        record: dict[str, object] = {
            "id": f"{density}/{image_path.stem}",
            "image_rel": relative.as_posix(),
            "annotation_rel": annotation_path.relative_to(args.root).as_posix(),
            "density_group": density,
            "width": width,
            "height": height,
            "orientation": "landscape" if width > height else "portrait",
            "captured_at": captured_at.isoformat() if captured_at else None,
            "capture_session": None,
            "file_size": image_path.stat().st_size,
            "sha256": None if args.skip_sha256 else sha256_file(image_path),
            "dhash64": dhash,
            "gray_mean": round(float(statistics.mean[0]), 4),
            "gray_std": round(float(statistics.stddev[0]), 4),
            **annotation,
        }
        records.append(record)
        if position % 100 == 0 or position == len(image_paths):
            print(f"Scanned {position}/{len(image_paths)} images", flush=True)

    assign_capture_sessions(records, args.session_gap_seconds)

    exact_groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record["sha256"]:
            exact_groups[str(record["sha256"])].append(index)
    exact_duplicate_groups = [indices for indices in exact_groups.values() if len(indices) > 1]

    near_union = UnionFind(len(records))
    hash_values = [int(str(record["dhash64"]), 16) for record in records]
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if (hash_values[left] ^ hash_values[right]).bit_count() <= args.near_hash_distance:
                near_union.union(left, right)
    near_duplicate_groups = group_indices(near_union)

    session_counts = Counter(str(record["capture_session"]) for record in records)
    density_counts = Counter(str(record["density_group"]) for record in records)
    orientation_counts = Counter(str(record["orientation"]) for record in records)
    report = {
        "root": str(args.root),
        "image_count": len(records),
        "density_counts": dict(sorted(density_counts.items())),
        "orientation_counts": dict(sorted(orientation_counts.items())),
        "session_gap_seconds": args.session_gap_seconds,
        "capture_session_count": len(session_counts),
        "capture_session_size": {
            "min": min(session_counts.values()) if session_counts else None,
            "max": max(session_counts.values()) if session_counts else None,
            "mean": round(sum(session_counts.values()) / len(session_counts), 4) if session_counts else None,
        },
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_image_count": sum(len(indices) for indices in exact_duplicate_groups),
        "exact_duplicate_groups": [
            [str(records[index]["id"]) for index in indices] for indices in exact_duplicate_groups
        ],
        "near_hash_distance": args.near_hash_distance,
        "near_duplicate_group_count": len(near_duplicate_groups),
        "near_duplicate_image_count": sum(len(indices) for indices in near_duplicate_groups),
        "near_duplicate_groups": [
            [str(records[index]["id"]) for index in indices] for indices in near_duplicate_groups
        ],
        "notes": [
            "Perceptual-hash groups are conservative leakage candidates, not automatic deletions.",
            "Capture sessions are filename-timestamp groups and must be reviewed before group-wise splitting.",
        ],
    }

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
