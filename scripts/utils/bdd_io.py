"""Scalabel JSON parsing and BDD100K MOT validation utilities.

CRITICAL PITFALL:
- Scalabel label JSON files store 2D bounding boxes as pixel corners:
  `box2d: {"x1": ..., "y1": ..., "x2": ..., "y2": ...}`
- Hugging Face viewer / COCO tables store boxes as `[x, y, w, h]`.
Always parse Scalabel `box2d` using x1, y1, x2, y2 and verify visually!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_TO_ID, IGNORE_CATEGORIES, resolve_category


def box2d_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    clip: bool = True,
) -> Optional[Tuple[float, float, float, float]]:
    """Convert pixel corner box (x1, y1, x2, y2) to normalized YOLO (cx, cy, w, h).

    Returns None if the resulting box has zero/negative width or height.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: {img_w}x{img_h}")

    if clip:
        x1 = max(0.0, min(float(img_w), float(x1)))
        x2 = max(0.0, min(float(img_w), float(x2)))
        y1 = max(0.0, min(float(img_h), float(y1)))
        y2 = max(0.0, min(float(img_h), float(y2)))

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None

    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = bw / img_w
    h = bh / img_h
    return cx, cy, w, h


def yolo_to_xyxy(
    cx: float,
    cy: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO (cx, cy, w, h) back to pixel corners (x1, y1, x2, y2)."""
    bw = w * img_w
    bh = h * img_h
    x1 = cx * img_w - bw / 2.0
    y1 = cy * img_h - bh / 2.0
    x2 = cx * img_w + bw / 2.0
    y2 = cy * img_h + bh / 2.0
    return x1, y1, x2, y2


def load_scalabel_video_json(json_path: Path) -> List[Dict[str, Any]]:
    """Load a per-video BDD100K MOT Scalabel JSON file.

    Supports both:
    - A JSON list of frame dicts: `[{"name": ..., "videoName": ..., "frameIndex": ..., "labels": [...]}, ...]`
    - A dict wrapper with a `"frames"` list (some converted mirrors use this).
    """
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "frames" in data and isinstance(data["frames"], list):
        return data["frames"]
    raise ValueError(f"Unsupported Scalabel JSON structure in {json_path}")


def extract_yolo_lines_from_frame(
    frame: Dict[str, Any],
    img_w: int,
    img_h: int,
    skip_crowd: bool = False,
) -> Tuple[List[str], Dict[str, int]]:
    """Extract normalized YOLO label lines from one Scalabel frame dict.

    Returns:
        (lines, stats_dict) where stats_dict counts kept, ignored, skipped_crowd,
        invalid_box, and unknown_categories.
    """
    lines: List[str] = []
    stats: Dict[str, int] = {
        "kept": 0,
        "ignored_cat": 0,
        "skipped_crowd": 0,
        "invalid_box": 0,
        "unknown_cat": 0,
    }
    unknown_names: Dict[str, int] = {}

    for lbl in frame.get("labels") or []:
        raw_cat = str(lbl.get("category", "")).strip()
        if raw_cat.lower() in IGNORE_CATEGORIES:
            stats["ignored_cat"] += 1
            continue

        canonical = resolve_category(raw_cat)
        if canonical is None:
            stats["unknown_cat"] += 1
            unknown_names[raw_cat] = unknown_names.get(raw_cat, 0) + 1
            continue

        attrs = lbl.get("attributes") or {}
        if skip_crowd and (attrs.get("crowd") or attrs.get("Crowd")):
            stats["skipped_crowd"] += 1
            continue

        box2d = lbl.get("box2d")
        if not isinstance(box2d, dict):
            stats["invalid_box"] += 1
            continue

        try:
            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
        except (KeyError, TypeError, ValueError):
            stats["invalid_box"] += 1
            continue

        yolo_box = box2d_to_yolo(x1, y1, x2, y2, img_w, img_h, clip=True)
        if yolo_box is None:
            stats["invalid_box"] += 1
            continue

        cls_id = CLASS_TO_ID[canonical]
        cx, cy, w, h = yolo_box
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        stats["kept"] += 1

    if unknown_names:
        stats["unknown_names"] = unknown_names  # type: ignore[assignment]
    return lines, stats


def build_scalabel_frame_prediction(
    video_name: str,
    frame_name: str,
    frame_index: int,
    detections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Format one frame's tracking predictions in BDD100K/Scalabel JSON format for TrackEval.

    Each item in `detections` should contain:
        track_id (int), category (str), x1, y1, x2, y2 (float), score (float).
    """
    labels = []
    for det in detections:
        labels.append({
            "id": str(int(det["track_id"])),
            "category": str(det["category"]),
            "score": round(float(det["score"]), 5),
            "box2d": {
                "x1": round(float(det["x1"]), 2),
                "y1": round(float(det["y1"]), 2),
                "x2": round(float(det["x2"]), 2),
                "y2": round(float(det["y2"]), 2),
            },
        })
    return {
        "name": frame_name,
        "videoName": video_name,
        "frameIndex": int(frame_index),
        "labels": labels,
    }
