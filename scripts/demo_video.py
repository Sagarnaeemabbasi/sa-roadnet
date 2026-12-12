"""Draw the detector's boxes on a video: live in a window (--live) or saved as a new mp4 (detector only, no SA layer).

    python scripts/demo_video.py "data/pakistan/videos/potholes (3).mp4" --live --imgsz 640 --no-blur

    python scripts/demo_video.py "data/pakistan/videos/potholes (3).mp4" --out outputs/demo/potholes3.mp4
    python scripts/demo_video.py data/karachi/videos/youtube/jXA2Gf1B1-k.mp4 --start 60 --seconds 60

Every --every-th frame is analysed; the boxes are kept on the frames in between so the video plays smoothly.
Box colour: green = confidence >= 0.5, orange = 0.25-0.5. Names: D00 longitudinal crack, D10 transverse crack,
D20 alligator crack, D40 pothole. Faces and number plates are blurred (as in the CLI) unless --no-blur.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

LABEL = {"D00": "crack (long.)", "D10": "crack (trans.)", "D20": "alligator crack", "D40": "pothole"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--every", type=int, default=3, help="analyse every n-th frame")
    ap.add_argument("--start", type=float, default=0.0, help="start second")
    ap.add_argument("--seconds", type=float, help="length to process")
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-blur", action="store_true")
    ap.add_argument("--live", action="store_true", help="show in a window while it plays (nothing saved unless --out)")
    ap.add_argument("--no-skip", action="store_true", help="live: analyse every frame (slow motion) instead of real time")
    args = ap.parse_args()

    model = YOLO(args.weights)
    blur = None
    if not args.no_blur:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from sa_roadnet.config import load_config
        from sa_roadnet.privacy import PrivacyFilter   # same blur as the CLI
        pf = PrivacyFilter(load_config(None, {"detector": {"device": args.device}}))
        blur = lambda f: pf.apply(f)[0]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, args.max_width / w)
    W, H = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    writer = None
    if not args.live or args.out:
        out = Path(args.out or f"outputs/demo/{Path(args.video).stem}_demo.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n_max = int(args.seconds * fps) if args.seconds else None
    i, dets, counts = 0, [], {}
    t0 = time.time()
    if args.live:
        print("live: press q (or Esc) in the video window to stop, space to pause")
    while True:
        if args.live and not args.no_skip:          # keep real time: jump over frames the CPU could not analyse
            target = int((time.time() - t0) * fps)
            while i < target - 1:
                if not cap.grab():
                    break
                i += 1
        ok, frame = cap.read()
        if not ok or (n_max is not None and i >= n_max):
            break
        frame = cv2.resize(frame, (W, H)) if (W, H) != (w, h) else frame
        if args.live or i % args.every == 0:
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            dets = [(r.names[int(c)], float(p), b) for c, p, b in
                    zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
            for n, _, _ in dets:
                counts[n] = counts.get(n, 0) + 1
        if blur is not None:
            frame = blur(frame)
        for name, p, (x1, y1, x2, y2) in dets:
            col = (0, 200, 0) if p >= 0.5 else (0, 165, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
            txt = f"{LABEL.get(name, name)} {p:.2f}"
            cv2.putText(frame, txt, (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, txt, (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.putText(frame, f"SA-RoadNet detector  t={args.start + i / fps:5.1f}s", (10, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if writer is not None:
            writer.write(frame)
        if args.live:
            cv2.imshow("SA-RoadNet (q = quit, space = pause)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                tp = time.time()
                while (cv2.waitKey(50) & 0xFF) not in (ord(" "), ord("q"), 27):
                    pass
                t0 += time.time() - tp
        i += 1
        if not args.live and i % (int(fps) * 10) == 0:
            print(f"  {i / fps:.0f} s done", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
        print(f"wrote {out}")
    if args.live:
        cv2.destroyAllWindows()
    print(f"{i / fps:.1f} s of video; detections: {counts}")

if __name__ == "__main__":
    main()
