<h1 align="center">TGR</h1>

<p align="center">
  <strong>Retaining deep features for fine-scale prediction in cassava whitefly detection</strong>
</p>

<p align="center">
  <a href="#abstract">Abstract</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/SKLEC1/TGR/releases/tag/v1.1">Model weights</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#data-and-evaluation">Data and evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

![Two close-ups of adjacent whiteflies, with annotations and predictions from YOLO26n, YOLO26s and TGR](assets/adjacent-whiteflies.png)

**Separating adjacent whiteflies.** Each row shows the same region of a cassava leaf. In these examples, TGR separates neighbouring whiteflies that YOLO26n and YOLO26s group in a single box.

## Abstract

Field teams count whiteflies on the undersides of cassava leaves to monitor insects that transmit crop viruses. A high-resolution photograph can capture hundreds of whiteflies, yet resizing it for detection can leave each insect just a few pixels wide. Accurate counts on heavily infested leaves depend on distinguishing neighbouring whiteflies at this scale.

We introduce a two-grid detector with local refinement (TGR) that retains deep backbone features and refines each merged box at the native resolution of the leaf photograph. The detector searches overlapping tiles, and a four-layer convolutional head adjusts each box using a 24 × 24 patch sampled around it.

Before refinement, the two-grid detector and a variant without the deep feature pathway achieved similar precision on heavily infested leaves. Retaining the pathway reduced misses by 24.3%. Across the test set, local refinement at native resolution increased average precision (AP) over intersection-over-union thresholds of 0.50 to 0.95 by 1.03 percentage points. We benchmarked TGR against seven representative detectors from three leading model families. TGR had the fewest parameters (1.594 million) and ranked second in AP (50.04%). It used about one-sixth as many parameters as YOLO26s, yet its AP was just 0.85 percentage points lower. The code, image splits, experimental results and trained TGR weights are available at <https://github.com/SKLEC1/TGR>.

## Quick start

Install [PyTorch and Torchvision](https://pytorch.org/get-started/locally/) for your device, then clone the repository and install the inference dependencies.

```bash
git clone https://github.com/SKLEC1/TGR.git
cd TGR
python -m pip install ultralytics==8.4.138 opencv-python==4.11.0.86
```

Download the [two-grid detector](https://github.com/SKLEC1/TGR/releases/download/v1.1/yolo26n_p2p3_context.pt) and [box refiner](https://github.com/SKLEC1/TGR/releases/download/v1.1/native_box_refiner.pt) into the repository root.

<details>
<summary>Download both checkpoints with curl</summary>

```bash
curl -fLO https://github.com/SKLEC1/TGR/releases/download/v1.1/yolo26n_p2p3_context.pt
curl -fLO https://github.com/SKLEC1/TGR/releases/download/v1.1/native_box_refiner.pt
```

</details>

Run this example from the repository root. The [sample photograph](assets/test_235.jpg) is the top leaf in the [whole-leaf comparison](#whole-leaf-detection-and-counting). TGR uses CUDA when available and otherwise runs on the CPU.

```python
import cv2
from tgr import TGR

model = TGR("yolo26n_p2p3_context.pt", "native_box_refiner.pt")
image = cv2.imread("assets/test_235.jpg")
boxes = model.predict(image, threshold=0.30)
print(f"{len(boxes)} whiteflies")
```

**Expected output** · `63 whiteflies`

Each row of `boxes` contains `[x1, y1, x2, y2, score]` in original photograph coordinates. To process your own leaf, replace the image path with a full-resolution photograph.

## Method

![An original leaf photograph is divided into overlapping tiles. Predictions are merged before the refiner samples native-resolution patches.](assets/pipeline.png)

1. **Detect on two fine grids.** The [detector](tgr/yolo26n-p2p3.yaml) retains the stride-32 backbone stage to supply context to P2 and P3. It predicts boxes at strides 4 and 8.
2. **Merge across tiles.** [TGR](tgr/model.py) maps each prediction back to the photograph, downweights boxes near internal tile edges and suppresses duplicates across overlapping tiles.
3. **Refine at native resolution.** The [refinement head](tgr/refinement.py) samples a 24 × 24 patch around each retained box and adjusts its four edges. Scores and counts stay unchanged.

<details>
<summary>Detector architecture and feature fusion</summary>

![The deep pathway feeds top-down fusion at strides 16, 8 and 4. Only P2 and P3 have prediction heads.](assets/architecture.png)

</details>

## Results

With **1.594 million parameters**, TGR was the smallest of the eight detectors. It reached **50.04% AP**, within 0.85 percentage points of YOLO26s with about one-sixth as many parameters.

![AP against deployed parameters, training time and latency. A star marks TGR on all three Pareto frontiers.](assets/trade-offs.png)

<details>
<summary>All eight detectors · 449 test photographs</summary>

| Detector | AP (%) ↑ | AP50 (%) ↑ | AP75 (%) ↑ | Params (M) ↓ | Training (h) ↓ | Mean latency (ms) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5n v7.0 | 39.42 | 80.21 | 34.37 | 1.761 | 15.140 | 88.17 |
| YOLOv8n | 46.50 | 87.61 | 45.32 | 3.006 | 7.524 | 35.57 |
| YOLO11n | 47.63 | 88.41 | 46.87 | 2.582 | 9.515 | 36.02 |
| YOLO26n | 47.78 | 89.34 | 46.92 | 2.375 | 9.374 | 35.48 |
| YOLO26s | 50.89 | 90.35 | 53.75 | 9.466 | 16.457 | 41.96 |
| Faster R-CNN–MobileNetV3 | 10.92 | 35.57 | 3.20 | 18.955 | 13.235 | 81.97 |
| RT-DETR-R18 | 45.83 | 87.11 | 44.11 | 21.854 | 23.419 | 74.71 |
| **TGR** | 50.04 | 89.51 | 52.21 | 1.594 | 12.805 | 39.42 |

AP averages IoU thresholds from 0.50 to 0.95 in steps of 0.05, with up to 1,000 detections per photograph. Mean latency covers tile extraction through final boxes on 60 decoded validation photographs using an RTX 4090 in FP32.

</details>

### Whole-leaf detection and counting

![Two cassava leaves and enlarged details, comparing annotations, YOLO26n, YOLO26s and TGR. TGR counts 63 and 165 whiteflies.](assets/whole-leaf.png)

The top leaf has 63 annotated whiteflies and the bottom leaf has 170. At a confidence threshold of 0.30, TGR counted **63** and **165**, respectively. The numbers refer to the whole photograph. The red rectangles mark the enlarged regions.

## Data and evaluation

We split the 2,999 photographs by image group (2,891 groups, target ratio 70/15/15, seed 20260904). The training, validation and test sets contain 2,100, 450 and 449 photographs, respectively.

| Resource | Contents |
| --- | --- |
| [Cassava Whitefly Dataset v3](https://doi.org/10.17632/5g38399z9p.3) | Original photographs and individual whitefly annotations |
| [Image split](https://github.com/SKLEC1/TGR/releases/download/v1.1/data_split.csv) | Relative paths, split assignments, image IDs, abundance groups and capture session IDs |
| [Experimental results](https://github.com/SKLEC1/TGR/releases/download/v1.1/results.zip) | Test metrics, per-image counts, results by abundance, scale and refinement ablations, and paired comparisons |

To check the examples above, filter `data_split.csv` to `split=test` and match `image_id` 235 and 426 to the `p2p3_native` rows in `counts_per_image.csv`.

| Inference setting | Use |
| --- | --- |
| `model.predict(image, threshold=0.30)` | Count at the common confidence threshold used for all detectors |
| `model.predict(image, threshold=0.215)` | Count at the threshold selected for TGR on the validation set |
| `model.predict(image, threshold=0)` | Retain the full merged score ranking for AP evaluation |
| `model.detect(image)` | Return separate arrays of boxes and scores before refinement |

## Citation

<details>
<summary>BibTeX for the TGR code and model release</summary>

```bibtex
@misc{tgr2026,
  title        = {Retaining deep features for fine-scale prediction in cassava whitefly detection},
  year         = {2026},
  howpublished = {GitHub},
  note         = {{TGR} code and model weights, version 1.1},
  url          = {https://github.com/SKLEC1/TGR/releases/tag/v1.1}
}
```

</details>

## Credits

The [detector definition](tgr/yolo26n-p2p3.yaml) adapts the Ultralytics YOLO26 architecture under [AGPL-3.0](licenses/ultralytics-LICENSE.txt).

Photographs come from Jeremy Tusubira's [Cassava Whitefly Dataset, version 3](https://doi.org/10.17632/5g38399z9p.3) (2022), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example photograph is the original `moderate_abundance/images/IMG_20190306_030623_4.jpg`, renamed `test_235.jpg`. The figures include crops, resized photographs, annotations and model predictions.
