"""Export YOLOv8 weights to OpenVINO (FP32/FP16/INT8) and optional TensorRT (FP16/INT8),
then validate each exported model on the held-out TEST split.

CRITICAL PITFALLS HANDLED:
1. Uses current Ultralytics `quantize=` API (`quantize=16`, `quantize=8`), avoiding
   deprecated `half=True` / `int8=True` flags.
2. INT8 calibration strictly uses TRAINING images (never test or val images) by
   writing a temporary calibration YAML pointing `val:` to `images/train`.
3. Reports exact model size in MB, overall mAP@0.5 / mAP@0.5:0.95, and per-class mAP.

Usage (CPU laptop — OpenVINO):
    python scripts/05_export_and_val.py \
        --weights models/best.pt \
        --data configs/bdd_mot.yaml \
        --targets openvino_fp32 openvino_fp16 openvino_int8

Usage (Colab T4 GPU — TensorRT):
    python scripts/05_export_and_val.py \
        --weights models/best.pt \
        --data configs/bdd_mot.yaml \
        --targets trt_fp16 trt_int8 --device 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_NAMES
from scripts.utils.sys_info import get_hardware_summary, get_model_size_mb


def build_train_calibration_yaml(source_yaml: Path, out_yaml: Path) -> Path:
    """Create a calibration YAML whose `val:` points to `images/train` (never test!)."""
    cfg = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    cfg["val"] = cfg["train"]
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def export_one(weights: Path, target: str, imgsz: int, cal_yaml: Path, device: str, out_dir: Path) -> Path:
    """Export one precision target and move it to a deterministic name under out_dir."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    kwargs: Dict[str, Any] = {"imgsz": imgsz}

    if target == "openvino_fp32":
        kwargs.update({"format": "openvino"})
    elif target == "openvino_fp16":
        kwargs.update({"format": "openvino", "quantize": 16})
    elif target == "openvino_int8":
        kwargs.update({"format": "openvino", "quantize": 8, "data": str(cal_yaml)})
    elif target == "trt_fp16":
        kwargs.update({"format": "engine", "quantize": 16, "device": device})
    elif target == "trt_int8":
        kwargs.update({"format": "engine", "quantize": 8, "data": str(cal_yaml), "device": device})
    else:
        raise ValueError(f"Unknown target: {target}")

    print(f"\n=== Exporting {target} ({kwargs}) ===")
    exported_path = Path(model.export(**kwargs))

    out_dir.mkdir(parents=True, exist_ok=True)
    if exported_path.is_dir():
        suffix = "_openvino_model" if target.startswith("openvino_") else ""
        dest = out_dir / f"{weights.stem}_{target}{suffix}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(exported_path), str(dest))
    else:
        dest = out_dir / f"{weights.stem}_{target}{exported_path.suffix}"
        if dest.exists():
            dest.unlink()
        shutil.move(str(exported_path), str(dest))
    print(f"Saved exported artifact -> {dest}")
    return dest


def validate_model(model_path: Path, data_yaml: Path, imgsz: int, device: str, split: str = "test") -> Dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    val_res = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device)
    box = val_res.box
    per_class = {}
    cls_indices = getattr(box, "ap_class_index", list(range(len(box.ap50))))
    for i, ap50 in enumerate(box.ap50):
        cls_id = int(cls_indices[i])
        name = val_res.names.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
        per_class[name] = {
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(box.ap[i]), 4),
        }
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8 to OpenVINO/TensorRT and validate mAP.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained best.pt")
    parser.add_argument("--data", type=Path, default=Path("configs/bdd_mot.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/exported"))
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["openvino_fp32", "openvino_fp16", "openvino_int8"],
        choices=["openvino_fp32", "openvino_fp16", "openvino_int8", "trt_fp16", "trt_int8"],
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="'cpu' for OpenVINO, '0' for TensorRT")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--report-out", type=Path, default=Path("outputs/benchmarks/export_accuracy.json"))
    args = parser.parse_args()

    results: Dict[str, Any] = {
        "source_weights": str(args.weights),
        "imgsz": args.imgsz,
        "calibration_split": "train (strictly no val/test leakage)",
        "eval_split": "test",
        "hardware": get_hardware_summary(),
        "models": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        cal_yaml = build_train_calibration_yaml(args.data, Path(tmp) / "bdd_mot_calib_train.yaml")
        for target in args.targets:
            exported = export_one(args.weights, target, args.imgsz, cal_yaml, args.device, args.out_dir)
            entry: Dict[str, Any] = {
                "path": str(exported),
                "size_mb": get_model_size_mb(exported),
            }
            if not args.skip_val:
                print(f"Validating {target} on held-out test split...")
                eval_device = "0" if target.startswith("trt_") else "cpu"
                entry["metrics"] = validate_model(exported, args.data, args.imgsz, eval_device, split="test")
                print(
                    f"  -> mAP@0.5={entry['metrics']['mAP50']:.4f}, "
                    f"mAP@0.5:0.95={entry['metrics']['mAP50_95']:.4f}, "
                    f"size={entry['size_mb']:.2f} MB"
                )
            results["models"][target] = entry

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved export accuracy report -> {args.report_out}")


if __name__ == "__main__":
    main()
