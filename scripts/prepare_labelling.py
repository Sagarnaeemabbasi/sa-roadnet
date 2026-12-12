"""Pick frames from road videos and pre-label them with the detector, ready for Roboflow / CVAT.

Frames are spread evenly over each video (n = duration / --every seconds, clamped to [--min, --max]).
The detector runs on the raw frame; the stored copy has faces and plates blurred (privacy filter).
Pre-labels are written in YOLO format, so annotators only correct boxes instead of drawing them all.

    python scripts/prepare_labelling.py --videos data/karachi/videos/youtube --out data/karachi/labelling \
        --weights results/finetune_pk/out/best.pt

Output: <out>/images/*.jpg, <out>/labels/*.txt, data.yaml, classes.txt, frames.csv, and <out>.zip for upload.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAMES = ["D00", "D10", "D20", "D40"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--every", type=float, default=12.0, help="about one frame per this many seconds")
    ap.add_argument("--min", type=int, default=5)
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--max-side", type=int, default=1280, help="downscale stored frames (labelling speed)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-blur", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    privacy = None
    if not args.no_blur:
        from sa_roadnet.config import load_config
        from sa_roadnet.privacy import PrivacyFilter
        privacy = PrivacyFilter(load_config(None, {"detector": {"device": args.device}}))

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    vids = sorted(p for d in args.videos for p in d.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"))
    rows, n_boxes = [], 0
    for vid in vids:
        cap = cv2.VideoCapture(str(vid))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = total / fps
        n = int(min(args.max, max(args.min, dur / args.every)))
        lo, hi = int(total * 0.03), int(total * 0.97)          # skip intro / outro titles
        idx = [lo + round(k * (hi - lo) / max(n - 1, 1)) for k in range(n)] if n > 1 else [total // 2]
        saved = 0
        for fi in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            s = min(1.0, args.max_side / max(h, w))
            if s < 1.0:
                frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            lines = []
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            stored = privacy.apply(frame)[0] if privacy else frame
            name = f"{vid.stem}_t{fi / fps:07.1f}".replace(".", "_")
            cv2.imwrite(str(args.out / "images" / f"{name}.jpg"), stored, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (args.out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            rows.append({"image": f"{name}.jpg", "video": vid.name, "time_s": round(fi / fps, 1), "prelabels": len(lines)})
            n_boxes += len(lines)
            saved += 1
        cap.release()
        print(f"{vid.name}: {dur:.0f} s -> {saved} frames", flush=True)

    (args.out / "classes.txt").write_text("\n".join(NAMES) + "\n")
    (args.out / "data.yaml").write_text("train: images\nnc: 4\nnames: [D00, D10, D20, D40]\n")
    with open(args.out / "frames.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "video", "time_s", "prelabels"])
        wr.writeheader()
        wr.writerows(rows)
    zip_path = shutil.make_archive(str(args.out), "zip", args.out)
    print(f"{len(rows)} frames, {n_boxes} pre-label boxes, {sum(r['prelabels'] > 0 for r in rows)} frames with boxes")
    print("upload:", zip_path)


if __name__ == "__main__":
    main()
