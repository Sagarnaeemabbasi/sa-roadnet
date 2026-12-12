# Fine-tuning on Pakistani potholes (Kaggle `sa-roadnet-finetune-pk` v3, T4, 2026-12-08)

Code: `kaggle/make_finetune_kernel.py`. Output in `out/` (new best.pt, feature_stats.npz, EM CPTs, tuned.yaml,
val.json, sa_pk_test/, sa_rdd_test/, training/). Offline comparison: `compare.json`; original system re-scored on
the same test frames: `orig_rows_frame440.json` -> `orig_sa_frame440/`. `v2_failed.log` = old figshare failure.

Setup
- Pakistan dataset (Zenodo 13832363) re-split BY VIDEO: test = frame_440 (129 frames), val = frame_550 (69), train = rest (938).
- RDD2022 from the Kaggle copy `aliabdelmenam/rdd-2022`; class ids mapped by agreement with our model
  (0->D00 98 %, 1->D10 100 %, 2->D20 98 %, 4->D40 100 %; id 3 dropped). Our 1,516 known test images held out.
- Train = 8,000 RDD train + PK train x3 (10,814); val = 1,000 RDD + 69 PK. From weights/best.pt, SGD lr0 0.002,
  2 h cap -> 17 epochs (val mAP50 still rising: 0.66 at the end). Surprise, tuning, EM re-learned on the new model.

| | Before | After |
|---|---|---|
| PK test video pothole mAP50 / mAP50-95 | 0.036 / 0.012 | **0.503 / 0.266** |
| PK test recall / precision | 0.227 / 0.067 | 0.383 / 0.734 |
| RDD test (1,516) mAP50 all classes | 0.613 | 0.590 (-2.3) |
| RDD test D40 mAP50 | 0.513 | 0.455 |
| RDD test D00 / D10 / D20 | 0.634 / 0.606 / 0.699 | 0.624 / 0.598 / 0.682 |
| PK frames flagged unfamiliar (frames with dets) | 77 % | 2 % |
| PK detections / precision conf >= 0.25 | 32 / 0.261 | 121 / 0.697 |
| PK SA precision (conf rank, same coverage) | 0.750 (0.625) | 0.828 (0.810) |
| PK wrong detections caught | 92 % | 81 % |
| PK ECE conf / SA | 0.213 / 0.369 | 0.137 / **0.094** |
| RDD ECE conf / SA | 0.166 / 0.048 (full test) | 0.109 / 0.070 |
| RDD flagged unfamiliar | 5.5 % | 9.1 % |

Reading
- Fine-tuning fixes the domain gap for potholes on an unseen Pakistani video (mAP50 0.04 -> 0.50) with small forgetting
  on RDD2022 (-2.3 mAP50, mostly D40).
- Self-awareness follows: surprise no longer flags these roads (77 % -> 2 %), SA calibrated again (ECE 0.37 -> 0.09).
- SA per-detection gain over confidence at equal coverage stays small (+0.02), same as on RDD2022.
- Caveats: one test video (129 frames); recall still 38 %; "before" PK SA numbers come from only 32 detections.
- Original system stays in weights/ (main RDD2022 results); fine-tuned system is in out/ (copy to weights/ for a
  Pakistani/Karachi demo).
