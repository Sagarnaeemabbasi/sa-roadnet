# Fine-tune on labelled Karachi frames (Kaggle kernel sagarabbasi/sa-roadnet-karachi-ft, 2026-12-12)

Data: 379 frames from 14 Karachi YouTube videos (tourist/dashcam angle, faces and plates blurred), labelled by
Sagar in Roboflow on top of model pre-labels. 263 boxes: D40 250 (incl. 45 boxes of a stray Roboflow class "b",
mapped to D40 on the labeller's word), D00 8, D20 4, D10 0. 66 frames left unannotated = no damage (null).
Labelling choices: potholes guessed under standing water, construction pits as D40, mud ignored, news-studio frames null.
Split by video (scripts/prepare_karachi.py): test 4 videos / 101 frames / 67 boxes (2DfcgeOOE7w, JwIrBJUDbjs,
k_o8rC-8JuY, zx2ocV5IqNo); val 3 videos / 62 frames / 38 boxes; train 7 videos / 216 frames / 158 boxes.
Training: from the Pakistan 960-px model, 960 px, Karachi train x4 + Pakistan train + 4,000 RDD2022; val = Karachi
val + Pakistan val; early stopping kept epoch 10 of 25 (val mAP50 jumps 0.07-0.57 between epochs: tiny val set).
Self-assessment re-learned on the local val frames. Total 2.2 GPU h.

| mAP50 (P / R) | Original 640 | Pakistan 960 | Karachi 960 |
|---|---|---|---|
| Karachi test, D40 (64 boxes) | 0.009 | 0.005 | 0.036 |
| Karachi test, all classes | 0.173 | 0.391 * | 0.103 |
| Karachi test, any damage | - | - | 0.070 (0.156 / 0.209) |
| Pakistan test (D40) | 0.036 | 0.683 | **0.816** (0.870 / 0.794) |
| RDD2022 test | 0.613 | 0.559 | 0.533 |
* driven by D00 = 1.0 on 2 boxes; not meaningful.

Self-awareness on the Karachi test (101 frames):
- Pakistan 960 system: 3 detections (all correct, conf <= 0.21); reports nothing.
- Karachi system: 29 detections, only 2 correct (precision at conf 0.25: 0.056, utility -7.0). The SA layer
  defers all of them (utility 3.86): it does not report wrong damage. 29% of these frames are flagged unfamiliar.
- Pakistan test with the Karachi system: SA precision 0.988 at 55% coverage, conf baseline 0.902; utility 6.67 vs 6.83.
- RDD2022 test: SA now reports only 15% of detections (precision 0.65); the local re-learning made it very
  cautious on RDD2022.

Conclusion: labels are correctly aligned (checked visually). Pothole detection on these Karachi YouTube videos
does not work with this amount of data: damage is small, distant and faint (road is a thin strip at the bottom of a
wide-angle frame), 158 training boxes are too few, and many labels are uncertain. The extra training did improve
the Pakistan test (0.683 -> 0.816). The self-awareness layer behaves safely on Karachi: it reports nothing rather
than wrong damage. Next step for real Karachi results: road-facing phone/dashcam recordings (camera tilted down).
weights/ still holds the Pakistan 960 system (not replaced).
