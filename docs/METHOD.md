# Two-grid detection with local refinement

## Detection and fusion

The tile detector keeps the stride-32 backbone stage. Top-down connections carry these features to P2 and P3, the only two prediction grids. The model definition and transfer rules are in `configs/models/` and `scripts/goal_compact_transfer.py`. Each 4,000 × 1,920 photograph or its portrait counterpart yields eight 1,280-pixel tiles. Each tile is resized to 640 × 640 for inference. Scores are adjusted near internal tile boundaries, then boxes are projected into original-image coordinates and merged using class-agnostic NMS at IoU 0.5.

## Local refinement

The four-layer head receives a 24 × 24 BGR patch centred on each merged box. The crop spans 1.8 times the box width and height. It predicts four offsets relative to the input box. Samples in the resolution control come from a photograph downsampled by a factor of two in both dimensions, with the same crop footprint. Both heads use the frozen detector and leave all confidence scores intact.

## Comparisons

| Question | Controlled comparison | File |
|---|---|---|
| Which prediction grids are needed? | Reuse the same four-scale detector weights while removing prediction outputs at inference. | [Validation scales](../results/validation_scales.csv) |
| Does the deep pathway contribute? | Train P2/P3 detectors with and without the stride-32 stage. | [Test metrics](../results/test_metrics.csv) |
| What does box refinement change? | Compare the same merged detections before and after coordinate correction. | [Test metrics](../results/test_metrics.csv) |
| What does the original resolution contribute? | Use matched inputs from half- and full-resolution photographs. | [Validation refinement](../results/validation_refinement.csv) |

The test set contains 449 original photographs. Confidence thresholds for counting are fixed at 0.30 or selected separately on the validation set. TGR inherits the two-grid detector's selected threshold of 0.215. The AP calculation uses the full score ranking and caps detections at 1,000 per photograph.
