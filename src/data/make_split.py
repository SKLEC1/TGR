from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


SPLITS = ("train", "val", "test")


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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def target_sizes(total: int, fractions: dict[str, float]) -> dict[str, int]:
    raw = {split: total * fractions[split] for split in SPLITS}
    result = {split: math.floor(raw[split]) for split in SPLITS}
    remainder = total - sum(result.values())
    for split in sorted(SPLITS, key=lambda name: raw[name] - result[name], reverse=True)[:remainder]:
        result[split] += 1
    return result


def make_groups(
    records: list[dict[str, object]],
    near_hash_distance: int,
    burst_gap_seconds: int,
) -> tuple[list[list[int]], dict[str, int]]:
    union_find = UnionFind(len(records))

    exact_hashes: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        exact_hashes[str(record["sha256"])].append(index)
    for indices in exact_hashes.values():
        for index in indices[1:]:
            union_find.union(indices[0], index)

    visual_hashes = [int(str(record["dhash64"]), 16) for record in records]
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if (visual_hashes[left] ^ visual_hashes[right]).bit_count() <= near_hash_distance:
                union_find.union(left, right)

    timed = sorted(
        (
            datetime.fromisoformat(str(record["captured_at"])),
            index,
        )
        for index, record in enumerate(records)
        if record["captured_at"] is not None
    )
    temporal_edges = 0
    for (left_time, left), (right_time, right) in zip(timed, timed[1:]):
        gap = (right_time - left_time).total_seconds()
        if left_time.date() == right_time.date() and gap <= burst_gap_seconds:
            union_find.union(left, right)
            temporal_edges += 1

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        grouped[union_find.find(index)].append(index)
    groups = sorted(grouped.values(), key=lambda indices: str(records[min(indices)]["id"]))
    diagnostics = {
        "group_count": len(groups),
        "multi_image_group_count": sum(len(group) > 1 for group in groups),
        "multi_image_group_images": sum(len(group) for group in groups if len(group) > 1),
        "max_group_size": max(map(len, groups), default=0),
        "temporal_edge_count": temporal_edges,
    }
    return groups, diagnostics


def group_features(group: list[int], records: list[dict[str, object]]) -> dict[str, object]:
    strata: Counter[str] = Counter()
    objects: Counter[str] = Counter()
    for index in group:
        record = records[index]
        density = str(record["density_group"])
        stratum = f"{density}|{record['orientation']}|q{record['count_quantile_bin']}"
        strata[stratum] += 1
        objects[density] += int(record["valid_object_count"])
    return {"size": len(group), "strata": strata, "objects": objects}


def assignment_score(
    split: str,
    feature: dict[str, object],
    current_sizes: Counter[str],
    current_strata: dict[str, Counter[str]],
    current_objects: dict[str, Counter[str]],
    size_targets: dict[str, int],
    stratum_targets: dict[str, dict[str, float]],
    object_targets: dict[str, dict[str, float]],
) -> float:
    size = int(feature["size"])
    if current_sizes[split] + size > size_targets[split] + 1:
        return float("inf")
    size_load = (current_sizes[split] + size) / max(size_targets[split], 1)
    strata = feature["strata"]
    objects = feature["objects"]
    stratum_load = sum(
        count
        * (current_strata[split][name] + count)
        / max(stratum_targets[split][name], 1.0)
        for name, count in strata.items()
    ) / max(sum(strata.values()), 1)
    object_total = sum(objects.values())
    object_load = sum(
        count
        * (current_objects[split][name] + count)
        / max(object_targets[split][name], 1.0)
        for name, count in objects.items()
    ) / max(object_total, 1)
    return 0.40 * size_load + 0.50 * stratum_load + 0.10 * object_load


def final_objective(
    current_sizes: Counter[str],
    current_strata: dict[str, Counter[str]],
    current_objects: dict[str, Counter[str]],
    size_targets: dict[str, int],
    stratum_targets: dict[str, dict[str, float]],
    object_targets: dict[str, dict[str, float]],
) -> float:
    score = 0.0
    for split in SPLITS:
        score += 4.0 * ((current_sizes[split] - size_targets[split]) / max(size_targets[split], 1)) ** 2
        for name, target in stratum_targets[split].items():
            score += ((current_strata[split][name] - target) / max(target, 1.0)) ** 2
        for name, target in object_targets[split].items():
            score += 0.25 * ((current_objects[split][name] - target) / max(target, 1.0)) ** 2
    return score


def assign_count_quantile_bins(records: list[dict[str, object]], bins: int = 5) -> None:
    by_density: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_density[str(record["density_group"])].append(index)
    for indices in by_density.values():
        indices.sort(key=lambda index: (int(records[index]["valid_object_count"]), str(records[index]["id"])))
        for rank, index in enumerate(indices):
            records[index]["count_quantile_bin"] = min(bins - 1, rank * bins // len(indices))


def assign_groups(
    groups: list[list[int]],
    records: list[dict[str, object]],
    fractions: dict[str, float],
    seed: int,
    trials: int,
) -> tuple[dict[int, str], float]:
    features = [group_features(group, records) for group in groups]
    size_targets = target_sizes(len(records), fractions)
    total_strata: Counter[str] = Counter()
    total_objects: Counter[str] = Counter()
    for feature in features:
        total_strata.update(feature["strata"])
        total_objects.update(feature["objects"])
    stratum_targets = {
        split: {name: count * fractions[split] for name, count in total_strata.items()}
        for split in SPLITS
    }
    object_targets = {
        split: {name: count * fractions[split] for name, count in total_objects.items()}
        for split in SPLITS
    }

    best_assignment: dict[int, str] | None = None
    best_score = float("inf")
    for trial in range(trials):
        rng = random.Random(seed + trial)
        order = list(range(len(groups)))
        rng.shuffle(order)
        order.sort(key=lambda index: len(groups[index]), reverse=True)
        current_sizes: Counter[str] = Counter()
        current_strata = {split: Counter() for split in SPLITS}
        current_objects = {split: Counter() for split in SPLITS}
        assignment: dict[int, str] = {}
        for group_index in order:
            feature = features[group_index]
            scores = {
                split: assignment_score(
                    split,
                    feature,
                    current_sizes,
                    current_strata,
                    current_objects,
                    size_targets,
                    stratum_targets,
                    object_targets,
                )
                for split in SPLITS
            }
            minimum = min(scores.values())
            candidates = [split for split in SPLITS if abs(scores[split] - minimum) < 1e-12]
            split = rng.choice(candidates)
            assignment[group_index] = split
            current_sizes[split] += int(feature["size"])
            current_strata[split].update(feature["strata"])
            current_objects[split].update(feature["objects"])
        score = final_objective(
            current_sizes,
            current_strata,
            current_objects,
            size_targets,
            stratum_targets,
            object_targets,
        )
        if score < best_score:
            best_score = score
            best_assignment = {
                record_index: assignment[group_index]
                for group_index, group in enumerate(groups)
                for record_index in group
            }
    if best_assignment is None:
        raise RuntimeError("No split assignment was produced")
    return best_assignment, best_score


def split_summary(records: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for split in (*SPLITS, "excluded"):
        selected = [record for record in records if record["split"] == split]
        result[split] = {
            "images": len(selected),
            "valid_objects": sum(int(record["valid_object_count"]) for record in selected),
            "density": dict(sorted(Counter(str(record["density_group"]) for record in selected).items())),
            "orientation": dict(sorted(Counter(str(record["orientation"]) for record in selected).items())),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the locked image-level benchmark split.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/images-v3.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/split-v1.jsonl"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/manifests/split-v1-report.json"),
    )
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--near-hash-distance", type=int, default=2)
    parser.add_argument("--burst-gap-seconds", type=int, default=2)
    args = parser.parse_args()

    source_records = load_jsonl(args.manifest)
    usable: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for source in source_records:
        record = dict(source)
        reasons = []
        if (record["width"], record["height"]) != (record["xml_width"], record["xml_height"]):
            reasons.append("annotation_image_dimension_mismatch")
        if reasons:
            record["split"] = "excluded"
            record["exclusion_reasons"] = reasons
            excluded.append(record)
        else:
            record["exclusion_reasons"] = []
            usable.append(record)

    assign_count_quantile_bins(usable)
    groups, group_diagnostics = make_groups(
        usable,
        near_hash_distance=args.near_hash_distance,
        burst_gap_seconds=args.burst_gap_seconds,
    )
    assignment, objective = assign_groups(
        groups,
        usable,
        fractions={"train": 0.70, "val": 0.15, "test": 0.15},
        seed=args.seed,
        trials=args.trials,
    )
    group_by_record = {
        record_index: f"leakage_group_{group_index + 1:04d}"
        for group_index, group in enumerate(groups)
        for record_index in group
    }
    for index, record in enumerate(usable):
        record["split"] = assignment[index]
        record["leakage_group"] = group_by_record[index]
    for record in excluded:
        record["leakage_group"] = None

    output_records = sorted(usable + excluded, key=lambda record: str(record["id"]))
    split_by_group: dict[str, set[str]] = defaultdict(set)
    for record in usable:
        split_by_group[str(record["leakage_group"])].add(str(record["split"]))
    leakage_violations = {
        group: sorted(splits) for group, splits in split_by_group.items() if len(splits) > 1
    }
    report = {
        "protocol": "cassava-whitefly-split-v1",
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": file_sha256(args.manifest),
        "seed": args.seed,
        "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "near_hash_distance": args.near_hash_distance,
        "burst_gap_seconds": args.burst_gap_seconds,
        "assignment_trials": args.trials,
        "assignment_objective": objective,
        "group_diagnostics": group_diagnostics,
        "excluded": [
            {"id": record["id"], "reasons": record["exclusion_reasons"]} for record in excluded
        ],
        "summary": split_summary(output_records),
        "leakage_violation_count": len(leakage_violations),
        "leakage_violations": leakage_violations,
        "invalid_boxes_policy": "Keep image; omit only boxes failing strict positive-area in-bounds validation.",
        "evaluation_policy": "Evaluate on untouched original-resolution test images after mapping tiled predictions to global coordinates.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in output_records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
