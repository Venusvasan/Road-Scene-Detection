"""Prepare BDD100K MOT validation split for YOLOv8 training & TrackEval evaluation.

Key guarantees:
1. Splits STRICTLY BY VIDEO (140 train / 30 val / 30 test by default), NEVER by frame.
2. Asserts zero video overlap across splits and persists reproducible split lists
   to `configs/splits/{train,val,test}_videos.txt`.
3. Parses Scalabel JSON `box2d` (`x1, y1, x2, y2` in pixels) — NOT COCO `[x, y, w, h]`.
4. Uses the 8 official BDD100K MOT classes from `configs/classes.py` and skips
   ignore categories (`other person`, `other vehicle`, `trailer`).
5. Also copies/links held-out test video GT JSONs into a clean folder for TrackEval.

Usage:
    python scripts/02_prepare_dataset.py \
        --raw-dir data/raw_bdd_mot \
        --out-dir data/bdd_mot_yolo \
        --n-train 140 --n-val 30 --n-test 30 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_NAMES, ID_TO_CLASS
from scripts.utils.bdd_io import extract_yolo_lines_from_frame, load_scalabel_video_json


def find_video_dirs_and_jsons(
    raw_dir: Path,
    images_dir: Optional[Path] = None,
    labels_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Discover per-video image folders and Scalabel JSON files under raw_dir."""
    search_img = images_dir or raw_dir
    search_lbl = labels_dir or raw_dir

    # Map video_name -> json_path (skip non-annotation JSONs like dataset_infos.json)
    jsons: Dict[str, Path] = {}
    for jp in sorted(search_lbl.rglob("*.json")):
        if jp.name.lower() in ("dataset_infos.json", "split_summary.json"):
            continue
        # Heuristic: per-video BDD100K MOT JSONs live in a folder with many json files
        # or have video-id-style names like `b1c9c847-3bda4659.json`.
        if "labels" in str(jp).lower() or "-" in jp.stem:
            jsons[jp.stem] = jp

    # Map video_name -> directory containing .jpg/.png frames
    video_dirs: Dict[str, Path] = {}
    for d in sorted(search_img.rglob("*")):
        if not d.is_dir():
            continue
        if d.name in jsons:
            # Verify it contains image files directly
            has_img = any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in d.iterdir() if p.is_file())
            if has_img:
                video_dirs[d.name] = d

    return video_dirs, jsons


def split_videos(
    video_names: List[str],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Deterministically split sorted video names into disjoint train/val/test sets."""
    total = len(video_names)
    if n_train + n_val + n_test != total:
        # Scale proportionally only if caller did not ask for exact 200
        if total == 200 and (n_train, n_val, n_test) != (140, 30, 30):
            raise ValueError(f"Expected counts summing to {total}, got {n_train}+{n_val}+{n_test}")
        ratio_train = n_train / (n_train + n_val + n_test)
        ratio_val = n_val / (n_train + n_val + n_test)
        n_train = round(total * ratio_train)
        n_val = round(total * ratio_val)
        n_test = total - n_train - n_val
        print(f"Adjusted split counts for {total} available videos -> {n_train} train / {n_val} val / {n_test} test")

    shuffled = sorted(video_names)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    train_v = sorted(shuffled[:n_train])
    val_v = sorted(shuffled[n_train : n_train + n_val])
    test_v = sorted(shuffled[n_train + n_val :])

    # Hard leakage assertion
    assert set(train_v).isdisjoint(val_v), "Video leakage between train and val!"
    assert set(train_v).isdisjoint(test_v), "Video leakage between train and test!"
    assert set(val_v).isdisjoint(test_v), "Video leakage between val and test!"
    return train_v, val_v, test_v


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    """Link (hardlink/symlink) or copy an image file safely on Windows/Linux."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def write_dataset_yaml(yaml_path: Path, dataset_root: Path) -> None:
    """Write Ultralytics bdd_mot.yaml with the canonical 8 classes."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# BDD100K MOT 2020 (validation split re-split by VIDEO)",
        "# Auto-generated by scripts/02_prepare_dataset.py",
        "",
        f"path: {dataset_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BDD100K MOT val split to YOLO format with video-level split.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_bdd_mot"))
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional explicit path to val video folders")
    parser.add_argument("--labels-dir", type=Path, default=None, help="Optional explicit path to val Scalabel JSONs")
    parser.add_argument("--out-dir", type=Path, default=Path("data/bdd_mot_yolo"))
    parser.add_argument("--splits-dir", type=Path, default=Path("configs/splits"))
    parser.add_argument("--yaml-out", type=Path, default=Path("configs/bdd_mot.yaml"))
    parser.add_argument("--n-train", type=int, default=140)
    parser.add_argument("--n-val", type=int, default=30)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    parser.add_argument("--skip-crowd", action="store_true", help="Skip boxes tagged as crowd/Crowd")
    parser.add_argument("--use-existing-splits", action="store_true", help="Reuse configs/splits/*.txt if present")
    args = parser.parse_args()

    video_dirs, jsons = find_video_dirs_and_jsons(args.raw_dir, args.images_dir, args.labels_dir)
    common_videos = sorted(set(video_dirs.keys()) & set(jsons.keys()))

    print(f"Discovered {len(video_dirs)} video folders, {len(jsons)} label JSONs, {len(common_videos)} matched videos.")
    if not common_videos:
        raise SystemExit(
            f"No matching video image folders and Scalabel JSONs found under {args.raw_dir}.\n"
            "Pass --images-dir and --labels-dir explicitly if the archive extracted into nested folders."
        )

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    if args.use_existing_splits and all((args.splits_dir / f"{s}_videos.txt").exists() for s in ("train", "val", "test")):
        train_v = [x.strip() for x in (args.splits_dir / "train_videos.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        val_v = [x.strip() for x in (args.splits_dir / "val_videos.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        test_v = [x.strip() for x in (args.splits_dir / "test_videos.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        print(f"Reusing existing splits: {len(train_v)} train / {len(val_v)} val / {len(test_v)} test")
    else:
        train_v, val_v, test_v = split_videos(common_videos, args.n_train, args.n_val, args.n_test, args.seed)
        (args.splits_dir / "train_videos.txt").write_text("\n".join(train_v) + "\n", encoding="utf-8")
        (args.splits_dir / "val_videos.txt").write_text("\n".join(val_v) + "\n", encoding="utf-8")
        (args.splits_dir / "test_videos.txt").write_text("\n".join(test_v) + "\n", encoding="utf-8")
        print(f"Saved split lists to {args.splits_dir}: {len(train_v)} train / {len(val_v)} val / {len(test_v)} test")

    split_map = {"train": train_v, "val": val_v, "test": test_v}
    summary = {
        "seed": args.seed,
        "skip_crowd": args.skip_crowd,
        "classes": CLASS_NAMES,
        "splits": {},
        "unknown_categories": {},
    }
    unknown_global: Counter = Counter()

    # TrackEval GT mirror for held-out test videos
    test_gt_dir = args.out_dir / "trackeval_gt_test"
    test_gt_dir.mkdir(parents=True, exist_ok=True)

    for split_name, videos in split_map.items():
        img_out = args.out_dir / "images" / split_name
        lbl_out = args.out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        frame_count = 0
        box_kept = 0
        ignored_cat = 0
        invalid_box = 0
        skipped_crowd = 0
        per_class: Counter = Counter()

        for vid in tqdm(videos, desc=f"Converting {split_name}"):
            vid_dir = video_dirs[vid]
            json_path = jsons[vid]

            if split_name == "test":
                shutil.copy2(json_path, test_gt_dir / json_path.name)

            frames = load_scalabel_video_json(json_path)
            # Determine image size once per video (verify first frame)
            vid_img_size: Optional[Tuple[int, int]] = None

            for frame in frames:
                fname = frame.get("name")
                if not fname:
                    continue
                src_img = vid_dir / fname
                if not src_img.exists():
                    # Fallback: try just basename
                    src_img = vid_dir / Path(fname).name
                if not src_img.exists():
                    continue

                if vid_img_size is None:
                    img = cv2.imread(str(src_img))
                    if img is None:
                        continue
                    vid_img_size = (img.shape[1], img.shape[0])  # (w, h)
                img_w, img_h = vid_img_size

                lines, stats = extract_yolo_lines_from_frame(
                    frame, img_w=img_w, img_h=img_h, skip_crowd=args.skip_crowd
                )
                for line in lines:
                    cls_id = int(line.split(" ", 1)[0])
                    per_class[ID_TO_CLASS[cls_id]] += 1

                box_kept += stats["kept"]
                ignored_cat += stats["ignored_cat"]
                invalid_box += stats["invalid_box"]
                skipped_crowd += stats["skipped_crowd"]
                if "unknown_names" in stats:
                    unknown_global.update(stats["unknown_names"])  # type: ignore[arg-type]

                stem = src_img.stem
                dst_img = img_out / src_img.name
                dst_lbl = lbl_out / f"{stem}.txt"
                link_or_copy(src_img, dst_img, args.link_mode)
                dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                frame_count += 1

        summary["splits"][split_name] = {
            "videos": len(videos),
            "frames": frame_count,
            "boxes_kept": box_kept,
            "ignored_category_boxes": ignored_cat,
            "skipped_crowd_boxes": skipped_crowd,
            "invalid_boxes": invalid_box,
            "per_class_boxes": dict(sorted(per_class.items())),
        }

    summary["unknown_categories"] = dict(unknown_global)
    summary_path = args.splits_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_dataset_yaml(args.yaml_out, args.out_dir)

    print("\n=== Conversion Summary ===")
    for s, info in summary["splits"].items():
        print(f"  {s:5s}: {info['videos']:3d} videos | {info['frames']:6d} frames | {info['boxes_kept']:7d} boxes")
    if unknown_global:
        print("  WARNING — unrecognized categories skipped:", dict(unknown_global))
    print(f"Saved split summary -> {summary_path}")
    print(f"Saved dataset YAML  -> {args.yaml_out}")
    print(f"Saved TrackEval GT  -> {test_gt_dir}")
    print("Next step: python scripts/03_visualize_labels.py")


if __name__ == "__main__":
    main()
