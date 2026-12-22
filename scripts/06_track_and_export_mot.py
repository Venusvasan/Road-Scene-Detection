"""Run ByteTrack and BoT-SORT on held-out BDD100K MOT test videos and export results.

Key correctness guarantees:
1. Loops over each held-out video's frames STRICTLY IN ORDER.
2. Passes `persist=True` across frames of a video.
3. Resets the tracker cleanly (fresh YOLO instance) for every NEW video so Kalman
   state and track IDs never bleed from one video into the next.
4. Writes BOTH:
   - MOTChallenge format `.txt`: `frame,id,x,y,w,h,score,-1,-1,-1` (1-indexed frame)
   - BDD100K / Scalabel `.json` format (consumed directly by TrackEval `run_bdd100k.py`)
5. Measures real end-to-end detection + tracking FPS across all processed frames.

Usage:
    python scripts/06_track_and_export_mot.py \
        --weights models/best.pt \
        --raw-dir data/raw_bdd_mot \
        --split-file configs/splits/test_videos.txt \
        --tracker bytetrack \
        --tracker-name ByteTrack_YOLOv8s
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import ID_TO_CLASS
from scripts.utils.bdd_io import build_scalabel_frame_prediction
from scripts.utils.sys_info import get_hardware_summary


def find_video_dir(raw_dir: Path, video_name: str, images_dir: Path | None = None) -> Path:
    base = images_dir or raw_dir
    for candidate in base.rglob(video_name):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Video directory '{video_name}' not found under {base}")


def resolve_tracker_config(tracker_arg: str) -> str:
    """Allow short names ('bytetrack', 'botsort', 'bytetrack_bdd5fps', 'botsort_bdd5fps') or a YAML path."""
    p = Path(tracker_arg)
    if p.exists():
        return str(p.resolve())
    custom = PROJECT_ROOT / "configs" / "trackers" / f"{tracker_arg}.yaml"
    if custom.exists():
        return str(custom.resolve())
    if not tracker_arg.endswith(".yaml"):
        return f"{tracker_arg}.yaml"
    return tracker_arg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MOT tracking on held-out videos and export MOT + BDD JSON.")
    parser.add_argument("--weights", type=Path, required=True, help="Model weights (.pt or OpenVINO/TensorRT dir)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_bdd_mot"))
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional explicit folder holding video dirs")
    parser.add_argument("--split-file", type=Path, default=Path("configs/splits/test_videos.txt"))
    parser.add_argument("--tracker", default="bytetrack", help="bytetrack, botsort, bytetrack_bdd5fps, botsort_bdd5fps, or YAML path")
    parser.add_argument("--tracker-name", default=None, help="Output experiment name for TrackEval")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tracking"))
    args = parser.parse_args()

    from ultralytics import YOLO

    tracker_yaml = resolve_tracker_config(args.tracker)
    tracker_name = args.tracker_name or f"{Path(tracker_yaml).stem}_{args.weights.stem}"
    videos = [v.strip() for v in args.split_file.read_text(encoding="utf-8").splitlines() if v.strip()]

    exp_dir = args.out_dir / tracker_name
    mot_dir = exp_dir / "mot_txt"
    bdd_json_dir = exp_dir / "data"   # Matches TrackEval's default TRACKER_SUB_FOLDER='data'
    mot_dir.mkdir(parents=True, exist_ok=True)
    bdd_json_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {tracker_name} ({tracker_yaml}) on {len(videos)} held-out videos...")

    total_frames = 0
    total_time_s = 0.0
    total_boxes = 0

    for vid in tqdm(videos, desc="Tracking videos"):
        vid_dir = find_video_dir(args.raw_dir, vid, args.images_dir)
        frames = sorted(
            [p for p in vid_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        )
        if not frames:
            print(f"WARNING: No frames found in {vid_dir}")
            continue

        # Fresh YOLO instance per video guarantees clean tracker state (no ID/Kalman bleed!)
        model = YOLO(str(args.weights), task="detect")

        mot_lines: List[str] = []
        scalabel_frames: List[Dict[str, Any]] = []

        for frame_idx, img_path in enumerate(frames):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            t0 = time.perf_counter()
            results = model.track(
                source=img,
                tracker=tracker_yaml,
                persist=True,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            total_time_s += dt
            total_frames += 1

            dets: List[Dict[str, Any]] = []
            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.int().cpu().numpy()

                for (x1, y1, x2, y2), tid, score, cls_id in zip(xyxy, ids, confs, clss):
                    cat = ID_TO_CLASS.get(int(cls_id))
                    if cat is None:
                        continue
                    w = float(x2 - x1)
                    h = float(y2 - y1)
                    mot_lines.append(
                        f"{frame_idx + 1},{int(tid)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{score:.5f},-1,-1,-1"
                    )
                    dets.append({
                        "track_id": int(tid),
                        "category": cat,
                        "score": float(score),
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    })
                    total_boxes += 1

            scalabel_frames.append(
                build_scalabel_frame_prediction(
                    video_name=vid,
                    frame_name=img_path.name,
                    frame_index=frame_idx,
                    detections=dets,
                )
            )

        (mot_dir / f"{vid}.txt").write_text("\n".join(mot_lines) + ("\n" if mot_lines else ""), encoding="utf-8")
        (bdd_json_dir / f"{vid}.json").write_text(json.dumps(scalabel_frames), encoding="utf-8")

    fps = total_frames / total_time_s if total_time_s > 0 else 0.0
    avg_ms = (total_time_s / total_frames * 1000.0) if total_frames > 0 else 0.0
    stats = {
        "tracker_name": tracker_name,
        "tracker_config": tracker_yaml,
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "device": args.device,
        "hardware": get_hardware_summary(),
        "videos": len(videos),
        "total_frames": total_frames,
        "total_tracked_boxes": total_boxes,
        "total_time_s": round(total_time_s, 3),
        "avg_ms_per_frame": round(avg_ms, 2),
        "end_to_end_fps": round(fps, 2),
    }
    stats_path = exp_dir / "tracking_run_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nDone! {total_frames} frames in {total_time_s:.1f}s -> {fps:.2f} FPS ({avg_ms:.2f} ms/frame)")
    print(f"  MOT txt -> {mot_dir}")
    print(f"  BDD JSON (TrackEval) -> {bdd_json_dir}")
    print(f"  Stats -> {stats_path}")


if __name__ == "__main__":
    main()
