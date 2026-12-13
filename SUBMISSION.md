# SA-RoadNet: project submission

**Course:** Advanced Artificial Intelligence (MS), FAST-NUCES Karachi
**Supervisor:** Dr. Muhammad Farrukh Shahid
**Team:** Sagar (26K-7650), Muhammad Daniyal Qureshi (26K-7645)

SA-RoadNet is a road-damage detector that knows when it is not sure. YOLOv8s (with MC dropout) finds road damage
(cracks D00/D10/D20, potholes D40) in a video. A Bayesian self-assessment layer then decides for every detection
whether to **report** it, **re-check** it or **defer it to a human**, and it ranks reported damage by repair priority.
The layer is built on Damasio (proto-self: image quality), Haykin (perception-action cycle: human reviews re-learn the
network) and Friston (surprise: the system notices roads unlike its training data).

## What to look at

| Deliverable | Where |
|---|---|
| Project report, IEEE conference format (4 pages, PDF) | `report/SA-RoadNet_IEEE_Paper.pdf` |
| Extended technical report (13 pages, PDF) | `report/SA-RoadNet_Report.pdf` |
| Demo videos (detector boxes on real roads) | `demo_videos/` (best: `potholes_3_demo.mp4`) |
| Source code | `sa_roadnet/` (package), `scripts/` (training, tuning, evaluation, data preparation), `kaggle/` (GPU runs) |
| Trained models | `weights/` (installed system), `weights/original_640/`, `results/finetune_khi/out/best.pt` |
| Results of every experiment | `results/*/SUMMARY.md` + JSON files |
| Karachi labels (our own) | `data/karachi/yolo/labels/` (YOLO format, split by video), guide `data/karachi/LABELLING_GUIDE.md` |
| Unit tests | `tests/` (`pytest -q`) |

## Main results

| Experiment | Result | Details |
|---|---|---|
| RDD2022 test (4 classes, YOLOv8s) | mAP50 0.602 | `results/full_v4/SUMMARY.md` |
| Self-assessment on RDD2022 | precision of reported damage 0.699 -> **0.818**, calibration error 0.166 -> **0.048**, 77% of wrong detections caught | report Section 6 |
| Synthetic domain shift (night, blur, noise, ...) | surprise flags 61-87% of degraded frames as unreliable (5.5% of clean frames) | `results/robust_v1`, `results/robust_v2` |
| Real Pakistani potholes, before fine-tuning | pothole mAP50 0.04; surprise flags 75-77% of the frames as unfamiliar | `results/pakistan/SUMMARY.md` |
| Fine-tuned on Pakistani videos (640 / 960 px) | held-out video pothole mAP50 0.50 / 0.68 | `results/finetune_pk*/SUMMARY.md` |
| Fine-tuned on our Karachi labels | Pakistani video 0.82; held-out Karachi YouTube videos < 0.04 (road small and distant); SA defers all wrong Karachi detections | `results/finetune_khi/SUMMARY.md`, report Section 7.3 |
| Repair priority vs human rater | linear-weighted Cohen's kappa 0.11 (one rater) | `results/priority/sheet/kappa.json` |
| Model size (n / s / m) | mAP50 0.547 / 0.602 / 0.609 | `results/SIZE_COMPARISON.md` |

Honest limitations are listed in report Section 8. The main ones: the Karachi YouTube footage is not good enough for
pothole detection, and at the level of single detections the self-assessment layer adds little over the detector's own
confidence. Its value is calibration, an automatic operating point, and recognising unfamiliar or degraded input.

## How to run

```powershell
py -3.10 -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q

# full system on a video -> outputs/<run>/report.md, report.json, report.csv, heatmap images, review queue
.venv\Scripts\python -m sa_roadnet run path\to\road_video.mp4 --road-class Street

# watch the detector live in a window (q = quit, space = pause)
.venv\Scripts\python scripts\demo_video.py path\to\road_video.mp4 --weights results\finetune_khi\out\best.pt --live --imgsz 640 --no-blur
```

`README.md` lists every script and the full workflow (training on Kaggle, tuning, evaluation, review import).

## Data and licences

- RDD2022 (Arya et al., 2022), used for training and testing; not included in this repository.
- Pakistani pothole videos: Natha (2024), Zenodo, DOI 10.5281/zenodo.13832363, CC BY 4.0; not included.
- Karachi frames: 14 public YouTube videos (standard YouTube licence), used for academic research only. The videos and
  frames are not included; links are in `data/karachi/videos/youtube/SOURCES.md`, and our labels are in
  `data/karachi/yolo/labels/`. Faces and number plates are blurred in all frames and demo videos.

## Use of AI tools

This project was carried out with extensive help from an AI assistant, Claude Code (Anthropic). It wrote most of the
implementation (the `sa_roadnet` package, the scripts and the Kaggle notebooks) from the team's instructions, ran and
debugged the experiments, and drafted the report. The team chose the topic and the theoretical framing in the
proposal, made the design decisions, found and selected the Karachi videos, labelled the Karachi frames, rated repair
priorities, and reviewed the results and the text. All numbers come from the experiments in this repository.
