"""Visually verify converted YOLO bounding boxes on 20 random frames.

Reads the converted `.txt` YOLO labels back (NOT the original JSON) to confirm
that Scalabel `box2d` (x1, y1, x2, y2) -> YOLO (cx, cy, w, h) conversion lines up
properly on the actual image pixels.

Usage:
    python scripts/03_visualize_labels.py --data-dir data/bdd_mot_yolo --num-samples 20
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_COLORS_BGR, ID_TO_CLASS
from scripts.utils.bdd_io import yolo_to_xyxy


def draw_yolo_labels(img: np.ndarray, lbl_path: Path) -> int:
    """Draw YOLO normalized boxes on img in-place. Returns number of boxes drawn."""
    h, w = img.shape[:2]
    if not lbl_path.exists():
        return 0

    count = 0
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
        p1 = (max(0, int(round(x1))), max(0, int(round(y1))))
        p2 = (min(w - 1, int(round(x2))), min(h - 1, int(round(y2))))
        color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
        label = ID_TO_CLASS.get(cls_id, str(cls_id))

        cv2.rectangle(img, p1, p2, color, 2)
        cv2.putText(
            img,
            label,
            (p1[0], max(14, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        count += 1
    return count


def make_contact_sheet(images: List[np.ndarray], cols: int = 4, tile_w: int = 640, tile_h: int = 360) -> np.ndarray:
    rows = math.ceil(len(images) / cols)
    sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        sheet[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw converted YOLO boxes on sample frames.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/bdd_mot_yolo"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/label_checks"))
    args = parser.parse_args()

    img_dir = args.data_dir / "images" / args.split
    lbl_dir = args.data_dir / "labels" / args.split
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not imgs:
        raise SystemExit(f"No images found in {img_dir}")

    rng = random.Random(args.seed)
    chosen = rng.sample(imgs, min(args.num_samples, len(imgs)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiles: List[np.ndarray] = []

    for i, img_path in enumerate(chosen, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        n_boxes = draw_yolo_labels(img, lbl_path)
        header = f"{img_path.name} ({n_boxes} boxes)"
        cv2.putText(img, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        out_file = args.out_dir / f"{i:02d}_{img_path.name}"
        cv2.imwrite(str(out_file), img)
        tiles.append(img)

    if tiles:
        sheet = make_contact_sheet(tiles, cols=4)
        sheet_path = args.out_dir / f"contact_sheet_{args.split}.jpg"
        cv2.imwrite(str(sheet_path), sheet)
        print(f"Saved {len(tiles)} annotated frames + contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
