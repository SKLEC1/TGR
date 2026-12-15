# TGR

*Retaining deep features for fine-scale prediction in cassava whitefly detection*

TGR detects individual whiteflies on overlapping tiles of a cassava leaf photograph.
A stride-32 backbone stage supplies features to two prediction grids at strides 4 and 8.
After merging detections, the refinement head samples a 24 × 24 patch from the original
photograph for each box and adjusts its edges without changing its confidence score.

## Inference

Install [PyTorch and Torchvision](https://pytorch.org/get-started/locally/) for your
device and run `pip install ultralytics==8.4.138 opencv-python==4.11.0.86`.
Download the [detector](https://github.com/SKLEC1/TGR/releases/latest/download/yolo26n_p2p3_context.pt)
and [refinement head](https://github.com/SKLEC1/TGR/releases/latest/download/native_box_refiner.pt)
to the repository root. Run the following from that directory with your photograph.

```python
import cv2
from tgr import TGR

model = TGR("yolo26n_p2p3_context.pt", "native_box_refiner.pt")
image = cv2.imread("leaf.jpg")
boxes = model.predict(image, threshold=0.30)
print(len(boxes))
```

Each row contains `x1, y1, x2, y2, score` in the original image coordinates.
The common counting threshold is 0.30. TGR's validation-selected threshold is 0.215.
Use `threshold=0` to retain the entire merged ranking for AP evaluation.
`model.detect(image)` returns the boxes and scores before refinement.

## Data and results

The [image split](https://github.com/SKLEC1/TGR/releases/latest/download/data_split.csv)
uses paths relative to the [Cassava Whitefly Dataset, version 3](https://doi.org/10.17632/5g38399z9p.3).
The [results](https://github.com/SKLEC1/TGR/releases/latest/download/results.zip)
include detection, counting, timing and ablation results. Image IDs are numbered within each split.

The [detector definition](tgr/yolo26n-p2p3.yaml) adapts the Ultralytics YOLO26 architecture
under [AGPL-3.0](licenses/ultralytics-LICENSE.txt).
