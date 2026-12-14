# TGR · Cassava whitefly detection

**Retaining deep features for fine-scale prediction in cassava whitefly detection**

[中文复现说明](README.zh-CN.md) · [Method](docs/METHOD.md) · [Results](results/) · [Data split](data_split.jsonl) · [Dataset](https://doi.org/10.17632/5g38399z9p.3)

TGR predicts individual whiteflies on two fine grids while retaining the deep feature pathway. It merges detections across overlapping tiles and adjusts each box using a 24 × 24 patch from the original leaf photograph. The refinement step preserves the number of detections and their confidence scores.

| Test configuration | AP (IoU 0.50–0.95) | AP at IoU 0.75 | Deployed parameters | Mean ms per photograph |
|---|---:|---:|---:|---:|
| Two-grid detector | 49.01% | 49.76% | 1,581,810 | 36.19 |
| TGR | 50.04% | 52.21% | 1,593,522 | 39.42 |

[Results for all 11 configurations](results/test_metrics.csv) include seven external baselines, three architecture controls and TGR. AP is evaluated on 449 test photographs with a cap of 1,000 detections per photograph. Timings use 60 validation photographs on an RTX 4090.

## Trained TGR model

A normal clone includes the [tile detector](weights/trained/yolo26n_p2p3_context.pt), [native-resolution head](checkpoints/native_box_refiner.pt) and [half-resolution control](checkpoints/half_box_refiner.pt). Keep their relative paths to use the commands below. The image collection is hosted by the dataset authors.

## Environment and data

Run the commands from the repository root. The main experiments used Python 3.11, PyTorch 2.11.0, torchvision 0.26.0 and an RTX 4090 with CUDA 12.8. See [the environment notes](README.zh-CN.md) for the separate RT-DETR setup and the two upstream baseline repositories.

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/reproduce.py prepare --raw-root /path/to/CassavaWhiteflyDataset
```

Download the photographs and XML annotations from the [Cassava Whitefly Dataset, version 3](https://doi.org/10.17632/5g38399z9p.3). Pass the directory containing the three abundance groups. The preparation step reads the originals and uses `data_split.jsonl` to build the derived inputs.

## Training the two-grid detector

Place the official COCO-pretrained `yolo26n.pt` in `weights/pretrained/` for training. To use a trained detector, pass its path with `--weights` or use the relative path listed in `checkpoints.json`. The index includes SHA-256 hashes of the ten detector checkpoints and their validation thresholds. Use the packaged detector directly for evaluation. For a new training run, set up the dataset view first.

```bash
python scripts/reproduce.py view --config configs/goal_architecture/p2p3_context_s42_v1.json
python scripts/reproduce.py train --config configs/goal_architecture/p2p3_context_s42_v1.json
```

## Local refinement

`checkpoints/native_box_refiner.pt` and `checkpoints/half_box_refiner.pt` are the fitted heads for the native- and half-resolution comparisons. Both use the same frozen two-grid detector. For evaluation, `--native-refinement` or `--half-refinement` selects the corresponding input and weights. Omitting both options gives the base detector.

```bash
python scripts/reproduce.py predict --model-id yolo26n_p2p3_context --native-refinement --coco-gt data/processed/coco_gt_v1/instances_test.json --output runs/native_test
python scripts/reproduce.py evaluate --coco-gt data/processed/coco_gt_v1/instances_test.json --predictions runs/native_test/predictions.json --threshold 0.215 --output runs/native_metrics
```

To refit the heads, generate paired crops from the training photographs and frozen proposals, then fit the two resolutions on the same targets and in the same order. The resulting `full.pt` and `half.pt` files use the same format as the reference heads.

```bash
python scripts/train_box_refiner.py cache --weights weights/trained/yolo26n_p2p3_context.pt --output runs/refiner_patches
python scripts/train_box_refiner.py fit --cache runs/refiner_patches --output runs/fitted_heads
```

## Baseline and ablation weights

[Release v1.0](https://github.com/SKLEC1/TGR/releases/tag/v1.0) provides the trained detectors for the seven external baselines and the three architecture controls. TGR shares the detector with the two-grid control. To download the missing weights and check the local files, run:

```bash
python scripts/download_controls.py
python scripts/download_controls.py --check-only
```

For a subset, use `--models yolo26n yolo26n_p2`. The download script verifies SHA-256 and leaves existing files in place. In `checkpoints.json`, `sha256` identifies the release file and `original_sha256` records the training artifact. The YOLO metadata uses relative paths. Faster R-CNN and RT-DETR include their inference state dictionaries. Tensor values were checked against each selected checkpoint. The release does not provide training-resume files for those two models.

## Ablations and timing

With the trained four-scale parent (`--model-id yolo26n_p2`), `predict --prune` accepts `p2`, `p2p3` and `p2p3p4` for the shared-weight comparisons. Use the validation split for this analysis. [The method notes](docs/METHOD.md) document the independently trained architecture controls.

```bash
python scripts/reproduce.py predict --model-id yolo26n_p2 --prune p2p3p4 --coco-gt data/processed/coco_gt_v1/instances_val.json --output runs/three_grid_val
python scripts/measure_matched_latency.py --with-native-refinement --rtdetr-python /path/to/rtdetr/python --coco-gt data/processed/coco_gt_v1/instances_val.json --output runs/all11_latency
```

Checksums for the included detector and heads are listed in [the release manifest](release-manifest.json). The dataset and third-party software retain their respective terms. Third-party notices are in `licenses/`. `release-manifest.json` records file checksums for this distribution.
