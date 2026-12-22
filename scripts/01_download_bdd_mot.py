"""Download ONLY the validation split (images + labels) of dronefreak/BDD100K-MOT.

Verified repo layout (checked 23 Dec 2026):
    README.md
    data/images/track/val/<video>/<video>-<frame>.jpg   (200 videos, ~5.0 GB)
    data/labels/box_track_20/val/<video>.json           (200 Scalabel JSON files)

Uses `huggingface_hub.snapshot_download` with exact `allow_patterns` so it is
resumable, skips `train/`, `test/`, and the 432 MB `metadata_train.jsonl`, and
requires no manual zip extraction.

Usage:
    # Preview exact validation patterns / sample files without downloading ~5 GB:
    python scripts/01_download_bdd_mot.py --dry-run

    # Download validation split into data/raw_bdd_mot/:
    python scripts/01_download_bdd_mot.py --out-dir data/raw_bdd_mot

Notes:
- Unofficial mirror of BDD100K MOT 2020 on Hugging Face.
- Educational, research, and not-for-profit use only (see DATA_LICENSE.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List


REPO_ID = "dronefreak/BDD100K-MOT"

VAL_ALLOW_PATTERNS: List[str] = [
    "README.md",
    "data/images/track/val/**",
    "data/labels/box_track_20/val/**",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ONLY the BDD100K MOT validation split from Hugging Face."
    )
    parser.add_argument("--repo-id", default=REPO_ID, help=f"Hugging Face dataset repo (default: {REPO_ID})")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_bdd_mot"), help="Output directory")
    parser.add_argument("--dry-run", action="store_true", help="Inspect validation folders without downloading")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel download threads")
    parser.add_argument(
        "--include-metadata-jsonl",
        action="store_true",
        help="Also fetch data/metadata_validation.jsonl (~69 MB; not required for YOLO conversion)",
    )
    args = parser.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    patterns = list(VAL_ALLOW_PATTERNS)
    if args.include_metadata_jsonl:
        patterns.append("data/metadata_validation.jsonl")

    if args.dry_run:
        api = HfApi()
        print(f"Repo: {args.repo_id}")
        print("Allow patterns:")
        for pat in patterns:
            print(f"  - {pat}")
        val_imgs = list(api.list_repo_tree(args.repo_id, path_in_repo="data/images/track/val", repo_type="dataset"))
        val_lbls = list(api.list_repo_tree(args.repo_id, path_in_repo="data/labels/box_track_20/val", repo_type="dataset"))
        print(f"\nFound {len(val_imgs)} video folders in data/images/track/val/")
        print(f"Found {len(val_lbls)} label JSON files in data/labels/box_track_20/val/")
        print("Sample video folders:", [x.path.split("/")[-1] for x in val_imgs[:5]])
        print("Sample label files:  ", [x.path.split("/")[-1] for x in val_lbls[:5]])
        print("\nDry run complete. Nothing downloaded.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BDD100K MOT validation split from {args.repo_id} -> {args.out_dir.resolve()}")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(args.out_dir),
        max_workers=args.max_workers,
    )

    print(f"\nDone! Raw validation data stored under: {args.out_dir.resolve()}")
    print(
        "Next step:\n"
        f"  python scripts/02_prepare_dataset.py --raw-dir {args.out_dir} "
        f"--images-dir {args.out_dir / 'data/images/track/val'} "
        f"--labels-dir {args.out_dir / 'data/labels/box_track_20/val'}"
    )


if __name__ == "__main__":
    main()

