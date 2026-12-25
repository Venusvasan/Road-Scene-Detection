"""Fine-tune YOLOv8s (or YOLOv8n) on BDD100K MOT and validate on the held-out test split.

Intended to run on a GPU (e.g. Google Colab T4). For CPU-only machines, use the
Colab notebook at `notebooks/colab_train_and_tensorrt.ipynb`.

Usage:
    python scripts/04_train.py \
        --model yolov8s.pt \
        --data configs/bdd_mot.yaml \
        --epochs 40 --imgsz 640 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_NAMES
from scripts.utils.sys_info import get_hardware_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on BDD100K MOT and evaluate on test split.")
    parser.add_argument("--model", default="yolov8s.pt", help="Pretrained checkpoint (yolov8s.pt or yolov8n.pt)")
    parser.add_argument("--data", type=Path, default=Path("configs/bdd_mot.yaml"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device index ('0') or 'cpu'")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="bdd_mot_yolov8s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-test-val", action="store_true")
    parser.add_argument("--metrics-out", type=Path, default=Path("outputs/benchmarks/pytorch_test_metrics.json"))
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    project_path = str(Path(args.project).resolve())
    train_results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=project_path,
        name=args.name,
        seed=args.seed,
        plots=True,
    )

    save_dir = Path(train_results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_pt}")

    if args.skip_test_val:
        return

    print("Evaluating best.pt on held-out TEST split...")
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(data=str(args.data), split="test", imgsz=args.imgsz, device=args.device)

    per_class = {}
    box = val_res.box
    cls_indices = getattr(box, "ap_class_index", list(range(len(box.ap50))))
    for i, ap50 in enumerate(box.ap50):
        cls_id = int(cls_indices[i])
        name = val_res.names.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
        per_class[name] = {
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(box.ap[i]), 4),
        }

    payload = {
        "weights": str(best_pt),
        "imgsz": args.imgsz,
        "split": "test",
        "hardware": get_hardware_summary(),
        "overall": {
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
        },
        "per_class": per_class,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Overall Test mAP@0.5:      {payload['overall']['mAP50']:.4f}")
    print(f"Overall Test mAP@0.5:0.95: {payload['overall']['mAP50_95']:.4f}")
    print(f"Saved metrics JSON -> {args.metrics_out}")


if __name__ == "__main__":
    main()
