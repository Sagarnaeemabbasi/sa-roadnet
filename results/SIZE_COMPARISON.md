# Model-size comparison (proposal objective 2), Kaggle 2026-12-01/02

Kernels `sa-roadnet-size-n` and `sa-roadnet-size-m` (outputs in `results/size_n/`, `results/size_m/`);
YOLOv8s is the main run in `results/full_v4/`. Same data (RDD2022, 4 classes, per-country 80/10/10
split), same pipeline (MC-dropout head, 640 px, surprise fit, tune + EM, evaluate). Each model had a
fixed GPU-time budget on one Tesla T4, not a fixed number of epochs.

| | YOLOv8n | YOLOv8s | YOLOv8m |
|---|---|---|---|
| Parameters | 3.2 M | 11.2 M | 25.9 M |
| Budget / epochs | 2.5 h / 37 | 8 h / 97 | 8.5 h / 44 |
| Val mAP50 at end | 0.537 (still rising) | 0.607 (flat) | 0.602 (flat since ~epoch 33) |
| **Test mAP50 / mAP50-95** | 0.547 / 0.280 | 0.602 / 0.313 | **0.609 / 0.322** |
| Test mAP50 D00 / D10 / D20 / D40 | 0.563 / 0.549 / 0.655 / 0.422 | 0.605 / 0.593 / 0.691 / 0.520 | 0.621 / 0.599 / 0.706 / 0.510 |
| T4 inference ms / image (Ultralytics) | 4.5 | 9.9 | 24.1 |
| Detector only (conf >= 0.25): precision / ECE | 0.672 / 0.159 | 0.699 / 0.166 | 0.684 / 0.146 |
| SA-RoadNet: reported share | 37 % | 50 % | 48 % |
| SA-RoadNet: precision (conf ranking at same coverage) | 0.815 (0.815) | 0.818 (0.814) | 0.785 (0.789) |
| SA-RoadNet: errors caught / ECE / utility | 85 % / 0.058 / 4.01 | 77 % / 0.048 / 4.33 | 76 % / 0.060 / 3.93 |
| Correct detections reported | ~955 | ~1,210 | ~1,261 |
| 90 % precision reachable at | 20 % of dets (33 % of correct) | 23 % (34 %) | 23 % (36 %) |

CPU speed (laptop, 2 threads, plain pass / full SA analysis): see `results/speed/speed_{n,m}.json`
and `speed.json` (s).

## Reading
- YOLOv8m: +0.007 mAP50 over s for ~2.4x inference time. It reports the most correct damage, but
  at slightly lower precision because it also produces more borderline detections.
- YOLOv8n: -0.055 mAP50; the budget ended while it was still improving, so the gap is an upper bound.
- The SA layer calibrates all three detectors (ECE 0.05-0.06 vs 0.15-0.17), and at equal coverage it
  again matches confidence ranking. The result is not specific to one detector.
- YOLOv8s stays the main model (best accuracy/cost). 90 % mAP50 is out of reach on RDD2022 with these
  models; bigger models give diminishing returns.
