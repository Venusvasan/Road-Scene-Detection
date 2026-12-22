"""Evaluate exported BDD100K tracking JSONs with official TrackEval (HOTA, MOTA, IDF1, IDSW).

Prerequisites:
    git clone https://github.com/JonathonLuiten/TrackEval.git

Usage:
    python scripts/07_eval_trackeval.py \
        --trackeval-dir TrackEval \
        --gt-folder data/bdd_mot_yolo/trackeval_gt_test \
        --trackers-folder outputs/tracking \
        --trackers ByteTrack_YOLOv8s BoTSORT_YOLOv8s
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrackEval BDD100K evaluation (HOTA, MOTA, IDF1, IDSW).")
    parser.add_argument("--trackeval-dir", type=Path, default=Path("TrackEval"))
    parser.add_argument("--gt-folder", type=Path, default=Path("data/bdd_mot_yolo/trackeval_gt_test"))
    parser.add_argument("--trackers-folder", type=Path, default=Path("outputs/tracking"))
    parser.add_argument("--trackers", nargs="+", required=True, help="Subfolder names inside --trackers-folder")
    parser.add_argument("--split", default="val", help="TrackEval split label (default: val)")
    parser.add_argument("--metrics", nargs="+", default=["HOTA", "CLEAR", "Identity"])
    args = parser.parse_args()

    run_script = args.trackeval_dir / "scripts" / "run_bdd100k.py"
    if not run_script.exists():
        raise SystemExit(
            f"TrackEval script not found at {run_script}.\n"
            "Clone it first:\n"
            "  git clone https://github.com/JonathonLuiten/TrackEval.git"
        )

    cmd = [
        sys.executable,
        str(run_script.resolve()),
        "--GT_FOLDER", str(args.gt_folder.resolve()),
        "--TRACKERS_FOLDER", str(args.trackers_folder.resolve()),
        "--TRACKERS_TO_EVAL", *args.trackers,
        "--SPLIT_TO_EVAL", args.split,
        "--METRICS", *args.metrics,
        "--USE_PARALLEL", "False",
    ]
    print("Running TrackEval:")
    print(" ", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
