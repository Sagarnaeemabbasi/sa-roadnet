# Domain-shift robustness test (Kaggle `sa-roadnet-robust` v2, 2026-12-01)

500 val + 600 test RDD2022 images, each in 6 versions: clean, night (x0.28 brightness + noise),
motion blur (21 px), Gaussian noise (sigma 30), JPEG q=10, haze. Same trained YOLOv8s (no retraining).
SA-A = BN learned (EM) on clean val only; SA-B = learned on clean + corrupted val.
t_clean = 0.409 = detector threshold that gives SA's coverage on clean val (strongest fair baseline).

## 1. Surprise detects bad conditions very well (frame level)
| | night | motion blur | noise | JPEG | haze |
|---|---|---|---|---|---|
| Surprise AUROC (corrupted vs clean image) | 0.93 | 0.98 | 0.94 | 0.87 | 0.90 |

## 2. Corruptions mainly destroy recall (correct detections vs clean)
night 56 %, motion blur 9 %, noise 43 %, JPEG 30 %, haze 86 %.
A per-detection Report/Defer decision cannot recover missed damage; only a frame-level response
(flag "this stretch was not inspected reliably / re-record") can. That is exactly what the
surprise signal supports.

## 3. Per-detection decisions (test, relevance = Eigen-CAM)
| corruption | det >= 0.25 prec | det >= t_clean prec | SA-B prec (conf rank at same coverage) | ECE det / SA-B | utility det_t / SA-B |
|---|---|---|---|---|---|
| clean | 0.741 | 0.842 | 0.840 (0.838) | 0.187 / 0.042 | 4.69 / 4.68 |
| night | 0.653 | 0.753 | 0.761 (0.753) | 0.138 / 0.064 | 3.50 / 3.61 |
| motion blur | 0.726 | 0.750 | 0.765 (0.765) | 0.379 / 0.233 | 2.93 / 2.85 |
| noise | 0.583 | 0.693 | 0.704 (0.700) | 0.095 / 0.114 | 2.94 / 3.06 |
| JPEG | 0.685 | 0.790 | 0.836 (0.836) | 0.265 / 0.099 | 3.56 / 3.84 |
| haze | 0.741 | 0.843 | 0.850 (0.841) | 0.244 / 0.057 | 4.45 / 4.52 |

- Calibration (ECE) is much better than raw confidence in 5 of 6 conditions.
- Utility beats the tuned threshold slightly in night, noise, JPEG and haze (+0.07 to +0.28);
  most of this comes from SA choosing a stricter operating point when conditions are poor.
- At equal coverage, SA's ranking is at most ~0.01 better than confidence ranking.
- Learning from corrupted examples (SA-B) improves calibration over SA-A, not decisions.

## 4. Does self-awareness add information beyond confidence? (pooled, logistic probe)
conf only 0.755 -> + entropy + re-check 0.756 -> + surprise + brightness + blur 0.762 (test AUROC).
Small but positive. Per-detection AUROCs: conf_mean 0.52-0.80; surprise, brightness, blur ~0.4-0.6.

## Conclusion for the report
Self-awareness signals are strong **frame-level** detectors of unreliable operating conditions
(AUROC 0.87-0.98) and give well-calibrated reliability, but add little **per-detection** ranking
beyond the detector's own confidence. The proposal's Report/Re-check/Defer per detection should be
complemented by a frame/segment-level "low-confidence coverage" flag driven by surprise.

## 5. Frame-level coverage flag (added to the pipeline: `sa_roadnet/selfmonitor/coverage.py`)
Frame unreliable if surprise > 1.25 x training threshold (= 95th percentile of clean val surprise),
brightness outside 60-210, or blur < threshold. Rates on TEST images:

| | clean (false alarm) | night | motion blur | noise | JPEG | haze |
|---|---|---|---|---|---|---|
| surprise only, all 600 images | 5.5 % | 61.7 % | 87.3 % | 66.8 % | 51.7 % | 48.0 % |
| full rule, images with detections | 8.1 % | 100 % | 27.3 % | 59.8 % | 38.5 % | 58.3 % |

In a video, consecutive unreliable frames (min 2, gap <= 1) become "stretches to re-record" in
report.md / report.json, with times and GPS. The Laplacian blur measure barely reacts to synthetic
motion blur; surprise is what catches it.

## 6. Grad-CAM re-run (Kaggle v3, 2026-12-01, `results/robust_v2/`)
The GPU device bug is fixed: all 7,314 detections (val + test) got a per-detection Grad-CAM value (0 fallbacks).
Relevance = share of the CAM heat inside the box that falls in the road band (lower 65 % of frame).

| test AUROC (relevance -> correct) | clean | night | motion | noise | JPEG | haze |
|---|---|---|---|---|---|---|
| Grad-CAM (per detection) | 0.44 | 0.50 | 0.37 | 0.49 | 0.51 | 0.47 |
| Eigen-CAM (frame) | 0.50 | 0.58 | 0.51 | 0.58 | 0.51 | 0.54 |

Neither map tells correct from wrong detections (Grad-CAM is even slightly inverse). EM learns the
node as neutral, so SA-A/SA-B precision, ECE and utility with Grad-CAM equal the Eigen-CAM numbers
within 0.01 (`results/robust_v2/out/robustness_grad.md`). The likely reason is the fixed road band:
almost all RDD2022 damage is in the lower frame anyway. A road-segmentation mask would be needed.
