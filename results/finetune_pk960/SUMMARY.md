# Fine-tune at 960 px (Kaggle kernel sagarabbasi/sa-roadnet-finetune-pk960)

Continued from the 640-px fine-tuned model (results/finetune_pk, "v3"). Settings: imgsz 960, batch 16, SGD lr0 0.002,
50 epochs max, 5 h cap. Early stopping (patience 15) ended training at epoch 23; best.pt = epoch 8.
Total kernel time 2.9 h. Test = Pakistani video frame_440 (129 frames); val = frame_550; RDD = 1,516 held-out images.

| | Original 640 | Fine-tuned 640 (v3) | Fine-tuned 960 |
|---|---|---|---|
| PK pothole mAP50 / mAP50-95 | 0.036 / 0.012 | 0.503 / 0.266 | **0.683 / 0.397** |
| PK recall / precision | 0.227 / 0.067 | 0.383 / 0.734 | **0.704 / 0.718** |
| PK GT boxes found (conf 0.25) | 9% | 44% | 54% |
| PK distinct potholes found (tracks) | 2 / 6 | 2 / 6 | 2 / 6 |
| RDD mAP50 | 0.613 | 0.590 | 0.559 |
| RDD D40 mAP50 | 0.513 | 0.455 | 0.441 |
| PK frames flagged unfamiliar | 77% | 2% | 0% |
| PK precision at conf 0.25 | 0.261 | 0.697 | 0.884 |
| PK SA precision (conf at same coverage) | 0.750 (0.625) | 0.828 (0.810) | 0.941 (0.902) |
| PK errors caught | 92% | 81% | 88% |
| PK utility conf / SA | -4.97 / 3.94 | 2.72 / 4.46 | **5.98 / 5.21** |
| PK ECE conf / SA | 0.213 / 0.369 | 0.137 / 0.094 | 0.442 / 0.210 |
| RDD ECE conf / SA | 0.166 / 0.048 | 0.109 / 0.070 | 0.153 / 0.073 |

Findings
- 960 px is the clear winner on Pakistan: recall nearly doubles (38% -> 70%) at the same precision.
- Cost: RDD mAP50 drops 5.4 points vs the original (all classes, most on D40).
- The per-pothole track metric is not informative: the test video has only 6 distinct potholes (4 seen in >= 3 frames);
  every model finds the same 2. More test videos (Karachi labels) are needed.
- The SA layer now *hurts* utility on Pakistan: raw detections are already 88% correct, but it still defers about
  half. Confidence is strongly under-confident (ECE 0.44). The EM network/thresholds are learned on RDD2022 reviews,
  so they should be re-learned from local (Karachi) reviews.
- tuned.yaml keeps blur_threshold 50 (the v3 run's 200 problem is gone) and sets detector imgsz 960.

Files: out/best.pt, feature_stats.npz, self_assessment_cpts.json, tuned.yaml, val.json, sa_pk_test/, sa_rdd_test/,
training/; compare.json (made by scripts/compare_finetune.py).
To use it in the CLI: copy best.pt, feature_stats.npz, self_assessment_cpts.json into weights/ (back up the
originals first) and use out/tuned.yaml as configs/tuned.yaml.
