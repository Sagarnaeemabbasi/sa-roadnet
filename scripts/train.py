"""Fine-tune YOLOv8 on RDD2022 with MC dropout in the detection head.

Run on Kaggle / Colab (single GPU). Example:
    python scripts/train.py --data data/rdd2022_yolo/rdd2022.yaml --model yolov8s.pt --epochs 60
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sa_roadnet.perception.mc_dropout import add_mc_dropout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8s.pt", help="yolov8n.pt or yolov8s.pt (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--device", default="0", help="single GPU (custom trainer is not used by DDP workers)")
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of the training set (smoke tests)")
    ap.add_argument("--hours", type=float, default=None, help="hard cap on training time (Kaggle limit is 12 h)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=None, help="initial learning rate (fine-tuning: e.g. 0.002)")
    ap.add_argument("--optimizer", default=None, help="e.g. SGD (default: Ultralytics auto)")
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class MCDropoutTrainer(DetectionTrainer):
        """Inserts dropout into the detect head right after the model is built,
        before the optimizer and EMA copy are created (works across Ultralytics versions)."""

        def get_model(self, cfg=None, weights=None, verbose=True):
            # build -> insert dropout -> THEN load weights, so a checkpoint that already has dropout
            # (fine-tuning from our best.pt) maps its head keys (cv3.i.3) onto the same layout
            m = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            n = add_mc_dropout(m, p=args.dropout)
            if weights is not None:
                m.load(weights)
            print(f"[SA-RoadNet] MC dropout layers in detect head: {n}")
            return m

    model = YOLO(args.model)
    model.train(
        trainer=MCDropoutTrainer,
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        project=args.project, name=args.name or Path(args.model).stem, resume=args.resume,
        patience=15, cos_lr=True, close_mosaic=10, seed=0, fraction=args.fraction,
        workers=args.workers, **({"time": args.hours} if args.hours else {}),
        **({"lr0": args.lr0} if args.lr0 else {}), **({"optimizer": args.optimizer} if args.optimizer else {}),
        # augmentations that mimic Karachi conditions: lighting changes, blur, noise
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5, degrees=0.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.05,
    )
    metrics = model.val(data=args.data, split="test")
    print("test mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
