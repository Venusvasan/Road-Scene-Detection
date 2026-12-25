"""Evaluate exported BDD100K tracking JSONs with official TrackEval (HOTA, MOTA, IDF1, IDSW).

Handles the exact schema bridge between modern Scalabel/BDD100K 2021 JSONs and
TrackEval's `trackeval/datasets/bdd100k.py`:
- Adds `index` from `frameIndex` (TrackEval sorts by `frame['index']`).
- Normalizes `attributes['Crowd']` from `attributes['crowd']` (default False).
- Ensures `labels` is always a list (never None).
- Keeps original GT and tracker JSONs completely untouched (stages normalized
  copies into a temporary directory before calling `run_bdd.py`).

Prerequisites:
    git clone https://github.com/JonathonLuiten/TrackEval.git

Usage:
    python scripts/07_eval_trackeval.py \
        --trackeval-dir TrackEval \
        --gt-folder data/bdd_mot_yolo/trackeval_gt_test \
        --trackers-folder outputs/tracking \
        --trackers ByteTrack_OV_INT8 BoTSORT_OV_INT8
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List


def normalize_bdd_json_for_trackeval(src_json: Path, dst_json: Path, is_gt: bool) -> None:
    """Write a TrackEval-compatible copy of one per-video BDD100K JSON file."""
    data = json.loads(src_json.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "frames" in data:
        data = data["frames"]

    normalized: List[Dict[str, Any]] = []
    for idx, frame in enumerate(data):
        frame_idx = frame.get("index", frame.get("frameIndex", idx))
        labels = []
        for ann in frame.get("labels") or []:
            if "box2d" not in ann or not isinstance(ann["box2d"], dict):
                continue
            item = dict(ann)
            if is_gt:
                attrs = dict(item.get("attributes") or {})
                if "Crowd" not in attrs:
                    attrs["Crowd"] = bool(attrs.get("crowd", False))
                item["attributes"] = attrs
            # TrackEval casts id to int
            try:
                item["id"] = int(item["id"])
            except (KeyError, TypeError, ValueError):
                continue
            labels.append(item)

        out_frame = dict(frame)
        out_frame["index"] = int(frame_idx)
        out_frame["labels"] = labels
        normalized.append(out_frame)

    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_json.write_text(json.dumps(normalized), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrackEval BDD100K evaluation (HOTA, MOTA, IDF1, IDSW).")
    parser.add_argument("--trackeval-dir", type=Path, default=Path("TrackEval"))
    parser.add_argument("--gt-folder", type=Path, default=Path("data/bdd_mot_yolo/trackeval_gt_test"))
    parser.add_argument("--trackers-folder", type=Path, default=Path("outputs/tracking"))
    parser.add_argument("--trackers", nargs="+", required=True, help="Subfolder names inside --trackers-folder")
    parser.add_argument("--split", default="val", help="TrackEval split label (default: val)")
    parser.add_argument("--metrics", nargs="+", default=["HOTA", "CLEAR", "Identity"])
    parser.add_argument("--output-folder", type=Path, default=Path("outputs/benchmarks/trackeval"))
    args = parser.parse_args()

    run_script = args.trackeval_dir / "scripts" / "run_bdd.py"
    if not run_script.exists():
        alt_script = args.trackeval_dir / "scripts" / "run_bdd100k.py"
        if alt_script.exists():
            run_script = alt_script
        else:
            raise SystemExit(
                f"TrackEval script not found at {run_script}.\n"
                "Clone it first:\n"
                "  git clone https://github.com/JonathonLuiten/TrackEval.git"
            )

    args.output_folder.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="trackeval_bdd_") as tmp:
        tmp_root = Path(tmp)
        staged_gt = tmp_root / "gt"
        staged_trackers = tmp_root / "trackers"
        staged_gt.mkdir(parents=True, exist_ok=True)

        gt_files = sorted(args.gt_folder.glob("*.json"))
        if not gt_files:
            raise SystemExit(f"No GT JSON files found in {args.gt_folder}")

        print(f"Staging {len(gt_files)} GT sequences for TrackEval schema...")
        for gf in gt_files:
            normalize_bdd_json_for_trackeval(gf, staged_gt / gf.name, is_gt=True)

        for trk in args.trackers:
            src_dir = args.trackers_folder / trk / "data"
            dst_dir = staged_trackers / trk / "data"
            dst_dir.mkdir(parents=True, exist_ok=True)
            for gf in gt_files:
                tf = src_dir / gf.name
                if not tf.exists():
                    raise SystemExit(f"Missing tracker prediction file: {tf}")
                normalize_bdd_json_for_trackeval(tf, dst_dir / gf.name, is_gt=False)

        shim = (
            "import numpy as np, sys, json; "
            "np.bool = bool; np.int = int; np.float = float; "
            f"sys.path.insert(0, {str(args.trackeval_dir.resolve())!r}); "
            "import trackeval; "
            "eval_cfg = trackeval.Evaluator.get_default_eval_config(); "
            "eval_cfg['USE_PARALLEL'] = False; "
            "eval_cfg['PRINT_ONLY_COMBINED'] = False; "
            "eval_cfg['PLOT_CURVES'] = False; "
            "ds_cfg = trackeval.datasets.BDD100K.get_default_dataset_config(); "
            f"ds_cfg['GT_FOLDER'] = {str(staged_gt.resolve())!r}; "
            f"ds_cfg['TRACKERS_FOLDER'] = {str(staged_trackers.resolve())!r}; "
            f"ds_cfg['OUTPUT_FOLDER'] = {str(args.output_folder.resolve())!r}; "
            f"ds_cfg['TRACKERS_TO_EVAL'] = {args.trackers!r}; "
            f"ds_cfg['SPLIT_TO_EVAL'] = {args.split!r}; "
            "evaluator = trackeval.Evaluator(eval_cfg); "
            "dataset_list = [trackeval.datasets.BDD100K(ds_cfg)]; "
            "metric_map = {'HOTA': trackeval.metrics.HOTA, 'CLEAR': trackeval.metrics.CLEAR, 'Identity': trackeval.metrics.Identity}; "
            f"metrics_list = [metric_map[m]() for m in {args.metrics!r} if m in metric_map]; "
            "evaluator.evaluate(dataset_list, metrics_list)"
        )
        print("Running official TrackEval (BDD100K evaluator, NumPy compat shim)...")
        subprocess.run([sys.executable, "-c", shim], check=True)
        print(f"\nTrackEval summary CSVs/TXTs saved under: {args.output_folder.resolve()}")


if __name__ == "__main__":
    main()
