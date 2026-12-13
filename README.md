# SA-RoadNet

Self-aware road damage detection and repair prioritisation (Advanced AI project, FAST-NUCES Karachi).
**Submission overview: [SUBMISSION.md](SUBMISSION.md)** - paper (IEEE format): `report/SA-RoadNet_IEEE_Paper.pdf`, extended report: `report/SA-RoadNet_Report.pdf`, demo videos: `demo_videos/`.
YOLOv8 finds road damage in a video; a Bayesian Network judges how reliable each detection is,
chooses **Report / Re-check / Defer to human**, and ranks reported damage by **repair priority**.
It also flags **stretches of road it could not inspect reliably** (night, blur, haze, compression).

## Results at a glance

| | Detector only (conf >= 0.25) | SA-RoadNet |
|---|---|---|
| Test mAP50 / mAP50-95 (YOLOv8s, RDD2022, 4 classes) | 0.602 / 0.313 | same detector |
| Precision of reported damage | 0.699 | **0.818** |
| Calibration error (ECE) | 0.166 | **0.048** |
| Wrong detections caught before reporting | 0 % | **77 %** |
| Frames flagged unreliable: clean / night / motion blur / noise | - | 5.5 % / 61 % / 87 % / 66 % |
| Speed per frame, laptop CPU / Tesla T4 | 0.33 s / 12 ms | 6.3 s / ~0.3 s |

Real Pakistani street potholes (public Zenodo dataset, CC BY 4.0): detector pothole mAP50 drops to 0.066
(recall 9 %), but surprise flags 75 % of those images as unfamiliar (AUROC 0.97 vs RDD2022) -> the system
knows it cannot be trusted there. See `results/pakistan/SUMMARY.md`.
Fine-tuned on the other videos of that dataset (split by video): pothole mAP50 on a held-out Pakistani video
0.036 -> 0.503, RDD2022 mAP50 0.613 -> 0.590, SA ECE on the Pakistani video 0.37 -> 0.09. Fine-tuned system in
`results/finetune_pk/out/` (copy into `weights/` + `configs/tuned.yaml` for a Pakistan/Karachi demo); see
`results/finetune_pk/SUMMARY.md`. A second run at 960-px input (`results/finetune_pk960/`) reaches pothole mAP50
0.683 (recall 0.70) on the same video, RDD2022 mAP50 0.559; there the SA deferral layer defers too much and should
be re-learned from local reviews (`results/finetune_pk960/SUMMARY.md`).

Model sizes (same pipeline, fixed GPU budget): test mAP50 YOLOv8n 0.547, **s 0.602**, m 0.609
(m costs ~2.4x the inference time); SA calibrates all three (ECE 0.05-0.06). See `results/SIZE_COMPARISON.md`.

At equal coverage the ranking equals a tuned confidence threshold (0.818 vs 0.814): the gain on
clean data is calibration and an automatic operating point. Details: `results/full_v4/SUMMARY.md`,
`results/robust_v1/SUMMARY.md`; paper: `report/SA-RoadNet_IEEE_Paper.pdf`; extended report: `report/SA-RoadNet_Report.pdf`.

## Run it on your own PC

### What you need

- **Python 3.10 or 3.11** (64-bit). On Windows tick "Add python.exe to PATH" during install.
- **Git**, about **3 GB of free disk** (PyTorch is the largest part) and **8 GB RAM**.
- **Internet on the first run**: `pip` downloads the packages, and Ultralytics downloads the small COCO model
  `yolov8n.pt` (6 MB) that blurs faces and number plates.
- **No GPU needed.** Everything runs on a normal CPU, just slowly (see "How long it takes" below).
  An NVIDIA GPU with CUDA PyTorch is used automatically with `--device 0`.
- Nothing else: the trained models (`weights/`), the configuration (`configs/`) and a sample video
  (`samples/pakistan_potholes_3.mp4`) are in this repository. No datasets need to be downloaded.

### 1. Install (once)

Windows (PowerShell):

```powershell
git clone https://github.com/Sagarnaeemabbasi/sa-roadnet.git
cd sa-roadnet
py -3.10 -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q          # should print "19 passed"
```

macOS / Linux:

```bash
git clone https://github.com/Sagarnaeemabbasi/sa-roadnet.git
cd sa-roadnet
python3.10 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # macOS: plain "pip install torch torchvision"
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

(On macOS/Linux write `.venv/bin/python` wherever the commands below say `.venv\Scripts\python`.)

### 2. Watch the detector live on a video

```powershell
.venv\Scripts\python scripts\demo_video.py samples\pakistan_potholes_3.mp4 --weights results\finetune_khi\out\best.pt --live --imgsz 640 --no-blur
```

A window plays the video with boxes on the damage (green = confident, orange = less sure). `q` / Esc quits,
space pauses. `--imgsz 640` makes it faster on a CPU (the model was trained at 960); `--no-blur` skips the
face/plate blurring for speed. Leave out `--live` to save a boxed copy to `outputs/demo/` instead.
Ready-made boxed videos are in `demo_videos/`.

### 3. Run the full self-aware system on a video

```powershell
.venv\Scripts\python -m sa_roadnet run samples\pakistan_potholes_3.mp4 --road-class Street --max-frames 20
```

This runs detection with MC dropout, the self-assessment Bayesian network (Report / Re-check / Defer), repair
priority and the coverage check, and writes a report to `outputs/<run_id>/` (see the table below).
`weights/` holds the 960-px Pakistan fine-tuned system; the original RDD2022 system is in `weights/original_640/`.
Options: `--weights`, `--device 0` (GPU), `--road-class Main|Secondary|Street`, `--max-frames N`,
`--sample-fps` (default 2), `--gpx drive.gpx` (GPS track).

### How long it takes

| | Laptop CPU | NVIDIA T4 GPU |
|---|---|---|
| Install | 5-15 min (downloads ~2 GB) | |
| Live detector demo | 1-3 analysed frames/s (video plays in real time, skipping frames) | real time |
| Full system, per analysed frame | about 6 s (8 MC-dropout passes) | about 0.3 s |
| `--max-frames 20` example above | about 2-3 min | a few seconds |

### Troubleshooting

- `py` not found: use `python -m venv .venv` (Windows) or install Python 3.10 from python.org.
- Very slow or "out of memory": close the browser, add `--imgsz 640`, and use `--max-frames`.
- No video window appears: `--live` needs a desktop session (not SSH); run without `--live` and open the saved mp4.
- Any other road video works too (`.mp4`, dashcam or phone, camera pointing at the road works best).

Results go to `outputs/<run_id>/`:

| File | Content |
|---|---|
| `report.md` | priority-ordered repair list, deferred items, share of frames reliably inspected, stretches to re-record |
| `report.json` | every item with all signals, BN posteriors and decision trace; `coverage_gaps` with times (and GPS) |
| `report.csv` | table version |
| `items/track_XXX.jpg` | frame with Eigen-CAM heatmap, box, action, reliability, priority |
| `review_queue.csv` | fill `correct` (y/n), `true_cls`, `true_priority`, then import (below) |

Human review closes the perception-action cycle:

```powershell
.venv\Scripts\python -m sa_roadnet review outputs\<run_id>\review_queue.csv
```

The reviews are stored in `outputs/memory.sqlite` and the self-assessment CPTs are re-estimated
with EM (`outputs/self_assessment_cpts.json`, loaded automatically next run).

## How the self-assessment network learns

- Hidden nodes ImageQuality, Familiarity and Reliability; a fixed `Correct` node anchors what
  Reliability means, so `reliability_score` = P(correct | evidence).
- All other tables are learned from labelled detections with EM, using the hand-set tables as a
  Dirichlet prior (`SelfAssessmentBN.fit_em`). Signals that carry no information become neutral.
- Confidence has 5 states with bins at validation quantiles (`decision.conf_bins`); the other
  thresholds are chosen by 2-fold cross-validated utility (`scripts/tune.py`).
- `configs/tuned.yaml` (written by `tune.py`) is merged over `configs/default.yaml` automatically.

## Workflow (proposal phases)

| Phase | What to run |
|---|---|
| 2 Data | Official RDD2022 zip (Figshare DOI 10.6084/m9.figshare.21431547, 13.3 GB, CC BY 4.0). Record Karachi videos. |
| 3 Pre-processing | `scripts/extract_rdd2022.py` (nested country zips, train parts only) -> `scripts/prepare_rdd2022.py` (VOC -> YOLO, splits); `scripts/extract_frames.py` (blurred Karachi frames for CVAT) |
| 4a Model | `scripts/train.py` (YOLOv8 + MC dropout via a custom trainer) and `scripts/fit_surprise.py` |
| 4b PGM | `sa_roadnet/bayes/`; `scripts/tune.py` tunes thresholds and learns CPTs on the validation split |
| 5 Evaluation | `scripts/evaluate.py` on the test split / labelled Karachi frames (`--ood-images` for domain-shift AUROC), with ablations; `--rows rows.json` re-evaluates offline from cached signals |
| 5d Real domain shift | `scripts/prepare_pakistan.py` (Pakistan Road Anomaly Dataset, potholes -> D40) -> `kaggle/make_pakistan_kernel.py` (GPU eval); `kaggle/kaggle_dns_fix.py` if your DNS cannot reach kaggleusercontent.com |
| 5e Fine-tune on Pakistan | `kaggle/make_finetune_kernel.py` (RDD2022 Kaggle copy + Pakistan train split, 2 h T4; re-learns surprise, tuning, EM; `--imgsz 960 --start v3` for the 960-px run) |
| 5f Fine-tune on Karachi (after labelling) | `scripts/prepare_karachi.py --zip data/karachi/labelled_yolov8.zip --out data/karachi/yolo` (split by video), then `kaggle/make_karachi_kernel.py` (960 px from the Pakistan model; re-learns surprise, tuning and EM from local labels; tests on held-out Karachi videos) |
| 5c Priority agreement | `kaggle/make_priority_kernel.py` (CPU kernel, picks 15 real detections per class with system priority) -> `scripts/make_priority_sheet.py` (rating PDF + one CSV per rater) -> `scripts/priority_kappa.py` (weighted Cohen's kappa). Pack: `results/priority/sheet/` |
| 5b Robustness | `scripts/robustness.py` (clean + night, motion blur, noise, JPEG, haze copies; GPU, built for Kaggle by `kaggle/make_robust_kernel.py`) -> `scripts/robustness_eval.py --rows-dir <out>` (offline analysis) |

`kaggle/make_kernel.py --mode full --model yolov8m.pt --hours 8.5 --batch 16 --slug sa-roadnet-size-m` builds
a separate kernel for another model size (outputs of `sa-roadnet-train` stay untouched).
`scripts/benchmark_speed.py --images <frames dir> [--weights ... --stats ...]` measures FPS of each stage (writes `results/speed/speed.json`).
`scripts/tune.py --rows val_rows.json` re-tunes offline from cached validation signals, no detector run.

### Training on Kaggle (automated)

```powershell
py -3.14 -m venv .kaggle-venv; .kaggle-venv\Scripts\pip install kaggle six   # needs ~/.kaggle/kaggle.json
.venv\Scripts\python kaggle\make_kernel.py --user <kaggle-user> --mode smoke --out _kaggle
.kaggle-venv\Scripts\kaggle datasets version -p _kaggle\code --dir-mode zip -m "code update"   # first time: datasets create
.kaggle-venv\Scripts\kaggle kernels push -p _kaggle\kernel --accelerator NvidiaTeslaT4
```
The kernel downloads the official zip itself, trains, fits surprise, tunes, evaluates and writes
everything to its output (`kaggle kernels output <user>/sa-roadnet-train -p results`).
The Kaggle account must be **phone-verified**, otherwise Kaggle silently disables GPU and internet.

Copy `best.pt` and `feature_stats.npz` from Kaggle into `weights/`. Without
`feature_stats.npz` the system still runs; the Surprise node is simply unobserved.

## Theory -> code map (proposal Table 3.1)

| Theory / concept | Code |
|---|---|
| Damasio proto-self (lighting, blur, motion, speed) | `selfmonitor/proto_self.py` |
| Damasio core self (scene -> reliability) | `bayes/self_assessment.py` (ImageQuality, Familiarity -> Reliability) |
| Damasio autobiographical self | `memory.py` (runs, decisions, reviews, past accuracy per class) |
| Haykin perceptor | `perception/detector.py` (YOLOv8 + MC dropout + TTA) |
| Haykin executive | `SelfAssessmentBN.decide` (max expected utility over Report / Re-check / Defer) |
| Haykin entropic state | predictive entropy over MC class votes (`Detection.entropy`) |
| Haykin feedback | `python -m sa_roadnet review` -> `update_from_reviews` |
| Haykin attention | `SARoadNet._attention_zoom` (re-examine a crop of uncertain regions) |
| Haykin working memory | neighbouring-frame window used in Re-check (`decision.recheck_window`) |
| Friston surprise | `selfmonitor/surprise.py` (Mahalanobis distance of backbone features) |
| Frame-level self-assessment | `selfmonitor/coverage.py` (unfamiliar / lighting / blur -> stretches to re-record; config `coverage`) |
| Friston active inference | Re-check = epistemic action that acquires the `Confirmation` observation |
| Wisdom vs intelligence | Defer action: the system knows when not to decide |
| CNN analyzers | `selfmonitor/analyzers.py` (Eigen-CAM, Grad-CAM, on-road relevance ratio) |
| Repair priority | `bayes/priority.py` (DamageType, Size -> Severity; + RoadClass, Persistence -> RepairPriority) |

## Notes and known limitations

- Eigen-CAM and Grad-CAM are implemented directly on YOLOv8 activations (same maths as
  `pytorch-grad-cam`), because YOLOv8's tuple outputs don't fit that library's model wrapper.
  LRP / Integrated Gradients are not implemented yet.
- The road region for the relevance ratio is approximated as the frame below 35 % of its height.
  With this band neither Eigen-CAM nor per-detection Grad-CAM relevance predicts correctness
  (AUROC about 0.5, `results/robust_v1/SUMMARY.md` section 6); EM learns it as neutral.
- Road class is set per video (`--road-class`) rather than from OpenStreetMap.
- Privacy blurring (`sa_roadnet/privacy.py`) uses COCO YOLOv8n with geometric rules (head band of
  people, lower-centre band of vehicles); it is not a dedicated face/plate detector. Use
  `privacy.mode: full` to blur whole people/vehicles. Raw frames are kept only during a run.
- Train on a single GPU: the dropout-insertion callback does not survive multi-GPU DDP.
- The self-awareness signals (lighting, blur, surprise) add little per-detection ranking beyond
  the detector's own confidence; their value is frame-level (coverage flag) and calibration.
- The Laplacian blur measure barely reacts to synthetic motion blur; surprise catches it.
- Domain shift is tested with synthetic corruptions and public Pakistani pothole images (also fine-tuned on them, one held-out test video) and 379 labelled Karachi YouTube frames (`results/finetune_khi/SUMMARY.md`: potholes not detected on held-out Karachi videos, mAP50 < 0.04; SA defers the wrong detections). Road-facing Karachi recordings are still needed.
- The 8 MC-dropout passes + TTA re-run the whole network, so SA analysis is ~19x slower than plain
  YOLO on CPU (fine for offline video at 1 sampled frame/s on a GPU). Running the MC passes through
  the dropout head only, re-using backbone features, would remove most of that cost.
