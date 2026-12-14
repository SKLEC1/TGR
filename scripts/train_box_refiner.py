"""Fit the paired native- and half-resolution heads from the released training split."""
import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss
from torchvision.ops import box_iou

from formal_common import atomic_json
from local_box_refiner import LocalBoxRefiner, sample_patches
from reproduce import ROOT, checkpoint, make_pipeline, raw_location

# Use the dataset reader and the eight-decimal YOLO representation used to fit the heads.
import sys
sys.path.insert(0, str(ROOT / "src" / "data"))
from prepare_yolo_tiles import labels_for_tile, parse_valid_boxes


def paired_examples(image, labels, proposals, rng):
    """Return aligned native crops, half-resolution crops and normalized offsets."""
    height, width = image.shape[:2]
    centres = labels[:, 1:3] * [width, height]
    sizes = labels[:, 3:5] * [width, height]
    annotations = np.column_stack((centres - sizes / 2, centres + sizes / 2)).astype(np.float32)
    if len(proposals):
        overlaps, indices = box_iou(torch.from_numpy(proposals), torch.from_numpy(annotations)).max(1)
        keep = np.flatnonzero(overlaps.numpy() >= 0.40)
        matched_boxes = proposals[keep]
        matched_targets = annotations[indices.numpy()[keep]]
    else:
        matched_boxes = matched_targets = annotations[:0]

    shifted = centres + rng.normal(0, 0.095, centres.shape) * sizes
    resized = sizes * np.exp(rng.normal(0, 0.15, sizes.shape))
    jittered = np.column_stack((shifted - resized / 2, shifted + resized / 2)).astype(np.float32)
    boxes = np.concatenate((matched_boxes, jittered))
    boxes[:, ::2] = boxes[:, ::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    box_sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.0)
    offsets = (np.concatenate((matched_targets, annotations)) - boxes) / np.tile(box_sizes, (1, 2))
    half = cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    return {"full": sample_patches(image, boxes), "half": sample_patches(half, boxes * 0.5), "delta": offsets}


def collect(raw, weights, output):
    rows = [json.loads(line) for line in (ROOT / "data_split.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows = sorted((row for row in rows if row["split"] == "train"), key=lambda row: row["id"])
    if len(rows) != 2100:
        raise ValueError("The released split has 2,100 training photographs.")
    random.Random(42).shuffle(rows)
    rng = np.random.default_rng(42)
    pipeline = make_pipeline("yolo26n_p2p3_context", weights)
    for start in range(0, len(rows), 100):
        groups = {"full": [], "half": [], "delta": []}
        for row in rows[start:start + 100]:
            image_path = raw / row["image_rel"]
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            height, width = image.shape[:2]
            coordinates, _ = parse_valid_boxes(raw / row["annotation_rel"], width, height)
            if not coordinates:
                continue
            lines, _, _ = labels_for_tile(coordinates, 0, 0, width, height, 0)
            labels = np.asarray([line.split() for line in lines], dtype=np.float32)
            proposals = pipeline.infer(image)["boxes"]
            for key, array in paired_examples(image, labels, proposals, rng).items():
                groups[key].append(array)
        np.savez(output / f"train{start // 100:02d}.npz", **{key: np.concatenate(a) for key, a in groups.items()})
        print(f"Cached {start + 100}/{len(rows)} photographs", flush=True)


def fit(mode, files, output):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = LocalBoxRefiner().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    for epoch in range(12):
        total_loss = 0.0
        examples = 0
        for i in rng.permutation(len(files)):
            with np.load(files[i]) as shard:
                inputs = torch.as_tensor(shard[mode], device="cuda")
                targets = torch.as_tensor(shard["delta"], device="cuda")
            order = torch.as_tensor(rng.permutation(len(targets)), device="cuda")
            for indices in order.split(512):
                loss = smooth_l1_loss(model(inputs[indices]), targets[indices], beta=0.06)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(indices)
                examples += len(indices)
        history.append(total_loss / examples)
        if epoch == 7:
            for group in optimizer.param_groups:
                group["lr"] *= 0.25
        print(f"{mode} epoch {epoch + 1}: {history[-1]:.6f}", flush=True)
    torch.save(model.cpu().state_dict(), output / f"{mode}.pt")
    atomic_json(output / f"train_{mode}.json", {"loss": history, "examples_per_epoch": examples,
                                               "params": sum(p.numel() for p in model.parameters())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    cache = commands.add_parser("cache", help="Prepare paired crops with the frozen two-grid detector.")
    cache.add_argument("--raw-root")
    cache.add_argument("--weights", help="Trained P2/P3 detector checkpoint (defaults to checkpoints.json).")
    cache.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("fit", help="Fit both heads to the same paired crops.")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        result = Path(staging) / "result"
        result.mkdir()
        if args.phase == "cache":
            _, weights = checkpoint("yolo26n_p2p3_context", args.weights)
            collect(raw_location(args.raw_root), weights, result)
        else:
            files = [args.cache / f"train{i:02d}.npz" for i in range(21)]
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
            torch.set_num_threads(2)
            for mode in ("full", "half"):
                fit(mode, files, result)
        result.rename(output)


if __name__ == "__main__":
    main()

