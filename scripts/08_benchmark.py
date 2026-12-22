"""Benchmark YOLOv8 PyTorch / OpenVINO / TensorRT latency (P50, P99) and FPS.

Follows strict benchmarking hygiene:
- Named hardware reported automatically (CPU model name, cores, RAM, GPU name).
- Batch size 1, explicit `imgsz` (default 640).
- 10 warm-up iterations discarded before timing.
- At least 200 real test frames timed (never synthetic zeros only).
- Reports BOTH end-to-end wall-clock latency (pre + infer + post) and Ultralytics
  internal breakdown (preprocess / inference / postprocess ms) so comparisons are honest.
- Writes JSON, CSV, and a Markdown table snippet ready for README.md.

Usage:
    python scripts/08_benchmark.py \
        --images-dir data/bdd_mot_yolo/images/test \
        --models pytorch_fp32=models/best.pt \
                 openvino_fp32=models/exported/best_openvino_fp32 \
                 openvino_fp16=models/exported/best_openvino_fp16 \
                 openvino_int8=models/exported/best_openvino_int8 \
        --device cpu --warmup 10 --num-frames 200
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.sys_info import get_hardware_summary, get_model_size_mb


def parse_model_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected label=path format, got: {spec}")
    label, raw_path = spec.split("=", 1)
    return label.strip(), Path(raw_path.strip())


def benchmark_one(
    label: str,
    model_path: Path,
    frame_paths: List[Path],
    imgsz: int,
    device: str,
    warmup: int,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    print(f"\n=== Benchmarking {label} ({model_path}) on device='{device}' ===")
    model = YOLO(str(model_path), task="detect")

    # Pre-load frames into RAM so disk I/O is excluded from inference timing
    imgs = []
    for p in frame_paths:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    if not imgs:
        raise RuntimeError("No readable images loaded for benchmark.")

    # Warm-up
    for i in range(warmup):
        model.predict(imgs[i % len(imgs)], imgsz=imgsz, device=device, verbose=False)

    # Timed runs (batch size 1)
    e2e_ms: List[float] = []
    pre_ms: List[float] = []
    inf_ms: List[float] = []
    post_ms: List[float] = []

    for img in imgs:
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=imgsz, device=device, verbose=False)
        t1 = time.perf_counter()
        e2e_ms.append((t1 - t0) * 1000.0)
        spd = res[0].speed
        pre_ms.append(float(spd.get("preprocess", 0.0)))
        inf_ms.append(float(spd.get("inference", 0.0)))
        post_ms.append(float(spd.get("postprocess", 0.0)))

    arr_e2e = np.asarray(e2e_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr_e2e, 50))
    p99_ms = float(np.percentile(arr_e2e, 99))
    mean_ms = float(np.mean(arr_e2e))
    fps_p50 = 1000.0 / p50_ms if p50_ms > 0 else 0.0
    fps_mean = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    size_mb = get_model_size_mb(model_path)
    result = {
        "label": label,
        "model_path": str(model_path),
        "device": device,
        "imgsz": imgsz,
        "batch_size": 1,
        "warmup_runs": warmup,
        "timed_frames": len(imgs),
        "includes_pre_post": True,
        "size_mb": size_mb,
        "p50_ms": round(p50_ms, 2),
        "p99_ms": round(p99_ms, 2),
        "mean_ms": round(mean_ms, 2),
        "fps_p50": round(fps_p50, 2),
        "fps_mean": round(fps_mean, 2),
        "breakdown_mean_ms": {
            "preprocess": round(float(np.mean(pre_ms)), 2),
            "inference": round(float(np.mean(inf_ms)), 2),
            "postprocess": round(float(np.mean(post_ms)), 2),
        },
    }
    print(
        f"  P50={p50_ms:.2f} ms | P99={p99_ms:.2f} ms | FPS(mean)={fps_mean:.2f} | "
        f"size={size_mb:.2f} MB | pre/inf/post={result['breakdown_mean_ms']}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 runtime latency and FPS.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Folder of held-out test images")
    parser.add_argument("--models", nargs="+", required=True, help="List of label=path entries")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmarks"))
    args = parser.parse_args()

    all_imgs = sorted([p for p in args.images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if len(all_imgs) < args.num_frames:
        print(f"WARNING: Only {len(all_imgs)} images available (requested {args.num_frames}).")
    selected = all_imgs[: args.num_frames]

    hw = get_hardware_summary()
    print(f"Hardware: CPU={hw['cpu']} | Cores={hw['logical_cores']} | RAM={hw['ram_gb']} GB | GPU={hw['gpu']}")

    rows: List[Dict[str, Any]] = []
    for spec in args.models:
        label, path = parse_model_spec(spec)
        rows.append(benchmark_one(label, path, selected, args.imgsz, args.device, args.warmup))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "gpu" if args.device != "cpu" else "cpu"
    json_path = args.out_dir / f"benchmark_{tag}.json"
    csv_path = args.out_dir / f"benchmark_{tag}.csv"
    md_path = args.out_dir / f"benchmark_{tag}.md"

    json_path.write_text(json.dumps({"hardware": hw, "results": rows}, indent=2), encoding="utf-8")

    fieldnames = [
        "label", "device", "imgsz", "batch_size", "timed_frames",
        "p50_ms", "p99_ms", "mean_ms", "fps_p50", "fps_mean", "size_mb",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    hw_label = hw["gpu"] if (args.device != "cpu" and hw["gpu"] != "None") else hw["cpu"]
    md_lines = [
        f"| Model | Hardware | ImgSz | Batch | P50 ms | P99 ms | FPS (mean) | Size MB |",
        f"|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['label']} | {hw_label} | {r['imgsz']} | {r['batch_size']} | "
            f"{r['p50_ms']:.2f} | {r['p99_ms']:.2f} | {r['fps_mean']:.2f} | {r['size_mb']:.2f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved:\n  JSON -> {json_path}\n  CSV  -> {csv_path}\n  MD   -> {md_path}")


if __name__ == "__main__":
    main()
