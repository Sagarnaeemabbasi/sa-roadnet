# CLI demo on 6 Pakistani pothole videos (Kaggle `sa-roadnet-cli-demo` v1, T4, 2026-12-08)

`python -m sa_roadnet run <video> --device 0 --road-class Street` (2 fps) with the RDD2022 system (orig) and the
Pakistan fine-tuned system (ft, results/finetune_pk/out). Videos are unlabelled, so no accuracy here.
Per-run summaries in out/demo_summary.json (the downloaded out/ft folders only partly arrived; orig run folders missing).

| Video (frames) | orig reported / deferred / items | ft reported / deferred / items | reliably inspected orig / ft |
|---|---|---|---|
| potholes (1) (13) | 1 / 2 / 3 | 1 / 1 / 2 | 0 % / 0 % |
| potholes (2) (10) | 1 / 1 / 2 | 0 / 3 / 3 | 0 % / 0 % |
| potholes (3) (84) | 9 / 10 / 19 | 18 / 17 / 35 | 5 % / 2 % |
| potholes (4) (333) | 12 / 15 / 27 | 11 / 37 / 48 | 42 % / 51 % |
| potholes (5) (19) | 2 / 2 / 4 | 2 / 1 / 3 | 5 % / 0 % |
| potholes_a (2) (8) | 1 / 2 / 3 | 2 / 0 / 2 | 0 % / 0 % |

Reading
- ft finds more damage items on the longer videos (3: 19 -> 35, 4: 27 -> 48) but defers many of them.
- Most frames are still marked "not reliably inspected": surprise says these videos (phone/web footage, 360p-4K)
  are unlike both RDD2022 and the Zenodo frames. The ft tuned.yaml also sets proto_self blur_threshold 200
  (orig 50), so ft calls many more frames blurry (e.g. video 3: 65 of 84) -> check before a Karachi demo.
- Speed on T4: 11-44 s per video including model load.
