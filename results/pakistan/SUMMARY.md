# Real domain shift: Pakistani pothole images (Kaggle `sa-roadnet-pakistan-eval` v3, 2026-12-07)

Data: Road Anomaly Dataset, Zenodo record 13832363 (CC BY 4.0, cite in report). Class 2 (pothole) only,
all splits: 1,136 street images, 1,675 pothole boxes, mapped to D40 (`scripts/prepare_pakistan.py`).
Cracks are not labelled there; many images are consecutive video frames. System unchanged
(YOLOv8s `weights/best.pt`, surprise stats, EM CPTs, `configs/tuned.yaml`). Run time 0.08 GPU h.

| | RDD2022 test (D40) | Pakistan potholes |
|---|---|---|
| Pothole mAP50 / mAP50-95 (as D40) | 0.520 / 0.231 | **0.066 / 0.016** |
| Pothole recall / precision | 0.453 / 0.652 | 0.087 / 0.292 |
| Same, any damage class counts | - | mAP50 0.071, R 0.094 |
| Images with any detection (conf >= 0.15) | - | 205 of 1,136 (380 detections, 92 % D40) |
| Surprise AUROC vs clean RDD2022 test images | - | **0.97** |
| Images flagged unfamiliar (surprise > 1.25 x threshold) | 5.5 % | **75 %** |
| Median surprise | 21.2 | 47.4 |
| Precision conf >= 0.25 | - | 0.402 |
| SA-RoadNet precision (conf ranking at same 48 % coverage) | - | 0.547 (0.525) |
| Wrong detections caught (Re-check / Defer) | - | 68 % |
| ECE confidence / SA-RoadNet | - | 0.122 / **0.291** |
| Utility per detection: conf >= 0.25 / SA | - | -3.00 / 1.33 |

Surprise, precision, ECE use only images with >= 1 detection (rows.json); surprise of the other images
was not saved.

## Reading
- The RDD2022-trained detector largely fails on Pakistani potholes (recall 9 %): big real domain shift.
- Frame-level self-awareness works: surprise separates these images from RDD2022 (AUROC 0.97) and the
  coverage flag would mark 75 % of them "not reliably inspected".
- Per detection SA is stricter and more precise than the detector (+0.15 over conf >= 0.25, +0.02 over
  confidence ranking at equal coverage), but its reliability is over-confident (ECE 0.29) because
  the BN was learned on RDD2022 -> needs local fine-tuning and review-based re-learning.
- Next: fine-tune YOLOv8 on this dataset's train split (+ Karachi frames) and re-test.
