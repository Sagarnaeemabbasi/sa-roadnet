# SA-RoadNet results: full run v4 (Kaggle, 2026-12-01)

## Detector: YOLOv8s + MC-dropout head, RDD2022 (official release, 4 classes)
97 epochs (8 h time cap, 1x Tesla T4). Test split: 2,810 images / 5,451 instances.

| Class | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| D00 longitudinal | 0.636 | 0.578 | 0.605 | 0.341 |
| D10 transverse | 0.628 | 0.570 | 0.593 | 0.295 |
| D20 alligator | 0.701 | 0.650 | 0.691 | 0.384 |
| D40 pothole | 0.652 | 0.453 | 0.520 | 0.231 |
| **all** | 0.654 | 0.563 | **0.602** | **0.313** |

## Self-awareness layer (1,220 test images, 2,977 detections at conf >= 0.15)
v1 = CPTs: only Reliability's children learned. v2 = all CPTs learned with EM (Correct node anchors
Reliability), 5 confidence bins, reliability_score = P(correct | evidence). Thresholds chosen by
2-fold CV on the validation split; test split untouched.

| | report % | precision | errors caught | ECE | AURC | utility |
|---|---|---|---|---|---|---|
| Detector only (conf >= 0.25) | 75.1 | 0.699 | - | 0.166 | 0.202 | 2.71 |
| SA-RoadNet v1 | 67.7 | 0.726 | 53.7 % | 0.122 | 0.240 | 3.21 |
| **SA-RoadNet v2** | 49.7 | **0.818** | **77.3 %** | **0.048** | 0.204 | **4.33** |

Ablations (v2): removing proto-self / entropy / surprise / analyzer changes utility by <= 0.05,
i.e. these signals are neutral on RDD2022 (in-distribution: 0.4 % poorly lit images).

## Honest comparison at equal coverage
| coverage | YOLO conf | MC mean conf | SA-RoadNet |
|---|---|---|---|
| 40 % | 0.842 | 0.846 | 0.840 |
| 49.7 % | 0.814 | 0.814 | 0.818 |
| 60 % | 0.763 | 0.768 | 0.770 |

At equal coverage SA-RoadNet ranks detections about as well as raw confidence (a conf threshold of
0.41 gives the same coverage). The demonstrated gains on in-distribution data are **calibration**
(ECE 0.166 -> 0.048) and an **automatically chosen, utility-optimal operating point**. Whether the
self-awareness signals add information beyond confidence must be tested under domain shift
(Karachi videos, corrupted images); RDD2022 cannot show it.

## Signal informativeness (AUROC for correct vs wrong, test)
conf_mean 0.783, confirmation 0.649, entropy 0.574 (lower = better), brightness 0.530, blur 0.534,
surprise 0.514, Eigen-CAM relevance 0.495 (no information: Eigen-CAM is per frame, not per detection).

## Known limitations
- EM reduces a hand-set but uninformative proto-self effect by ~72 %, not fully (latent ImageQuality
  has few observed children).
- Relevance uses frame-level Eigen-CAM; per-detection Grad-CAM not yet evaluated.
- ~50 % of detections deferred to human review with the current utility table (Report-if-wrong = -15).

Files: `out/` (Kaggle outputs), `eval_v2/results.json`, `tuned_v1.yaml` / `cpts_v1.json` (previous).
