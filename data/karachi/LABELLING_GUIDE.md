# Labelling guide (Roboflow) – Karachi frames

Files: `data/karachi/labelling.zip`. Frames from YouTube road videos, faces and number plates blurred,
boxes already drawn by the fine-tuned model (pre-labels). Your job is to **correct** them, not to draw from zero.
Sources and licences: `data/karachi/videos/youtube/SOURCES.md`.

## One-time setup (5 min)
1. Go to roboflow.com and sign up (free, Google login works).
2. Create Project -> **Object Detection** -> name `sa-roadnet-karachi`.
3. Classes: `D00`, `D10`, `D20`, `D40` (same spelling).
4. Upload -> drag the whole **unzipped** `labelling` folder (images + labels + data.yaml). Roboflow reads the YOLO
   boxes automatically. Choose "Save and continue", then assign images: half to Sagar, half to Daniyal
   (Roboflow -> Annotate -> Assign).
5. Invite Daniyal: Settings -> Workspace -> Invite (by email).

## For every image
- Wrong box (no damage there) -> click it -> Delete.
- Box too big / too small -> drag the corners until it touches the edges of the damage.
- Wrong class -> click box -> change class.
- Damage without a box -> press `B` (box tool), draw a box, pick the class.
- Always use the **box tool** (rectangle), not the polygon / pen tool: the model learns boxes. A rough box around the whole damage is enough, it does not have to follow the shape. (If a polygon slips in, the script turns it into its box.)
- No damage at all in the image -> delete all boxes and go to the next image (empty images are valid data).

| Class | Meaning | How it looks |
|---|---|---|
| D00 | Longitudinal crack | long crack along the driving direction |
| D10 | Transverse crack | crack across the road |
| D20 | Alligator crack | net / crocodile-skin pattern of cracks |
| D40 | Pothole | hole, broken surface, often with water or mud |

Rules
- Label only the road surface. Ignore damage on footpaths and walls.
- Skip damage that is too far away or too blurry to be sure about.
- One box per pothole; for a long crack one box around the whole crack.
- Open manholes, speed bumps, patches and shadows are NOT damage.

About 20-30 s per image. Frames with no damage: just mark them done (empty is fine and useful).

When finished: Generate -> Version, with these settings:
- **Preprocessing: remove "Resize"** (keep only Auto-Orient). The frames must stay full size, because the model
  is trained at 960 px; Roboflow's default resize to 640x640 would throw that detail away.
- **Augmentation: none.**
- Train/Valid/Test split: anything (all in Train is fine). Our script re-splits by video, so frames of one
  video never end up in both training and test.

Then Export -> **YOLOv8** format -> download the zip and put it in `data/karachi/` (name it
`labelled_yolov8.zip`). Claude will do the rest:
`scripts/prepare_karachi.py` (split by video) -> `kaggle/make_karachi_kernel.py` (fine-tune at 960 px, re-learn
the self-awareness layer from these local labels, test on held-out Karachi videos) -> report.
