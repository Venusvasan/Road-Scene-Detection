"""Download ONLY the validation split (images + labels) of BDD100K MOT 2020.

Uses the fast 2-zip archive mirror on Hugging Face (`mrhwl123/BDD100kMOT`),
which downloads in ~1-2 minutes on Colab/Kaggle instead of hitting rate limits
on 40,173 individual image files:
  - images20-track-val-1.zip       (4.98 GB — matches UC Berkeley's original zip)
  - box_track_labels_trainval.zip  (119.6 MB — Scalabel JSONs for train & val)

Notes:
- Unofficial mirror of BDD100K MOT 2020.
- Educational, research, and not-for-profit use only (see DATA_LICENSE.md).

Usage:
    python scripts/01_download_bdd_mot.py --out-dir data/raw_bdd_mot --extract
    python scripts/01_download_bdd_mot.py --dry-run
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import List


REPO_ID = "mrhwl123/BDD100kMOT"

FAST_ZIP_FILES: List[str] = [
    "images20-track-val-1.zip",
    "images20-track-val-1.zip.md5",
    "box_track_labels_trainval.zip",
]


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    """Extract a zip archive into out_dir."""
    print(f"Extracting {zip_path.name} -> {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast 2-zip download of BDD100K MOT validation split from Hugging Face."
    )
    parser.add_argument("--repo-id", default=REPO_ID, help=f"Hugging Face dataset repo (default: {REPO_ID})")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_bdd_mot"), help="Output directory")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be downloaded without downloading")
    parser.add_argument("--extract", action="store_true", help="Extract zip archives after download")
    parser.add_argument("--remove-zips", action="store_true", help="Delete zip files after extracting to save disk space")
    args = parser.parse_args()

    if args.dry_run:
        print(f"Repo: {args.repo_id}")
        print("Files to download:")
        for f in FAST_ZIP_FILES:
            print(f"  - {f}")
        print("Dry run complete. Nothing downloaded.")
        return

    from huggingface_hub import hf_hub_download

    args.out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []
    for filename in FAST_ZIP_FILES:
        print(f"Downloading {filename} from {args.repo_id} ...")
        local_path = Path(
            hf_hub_download(
                repo_id=args.repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(args.out_dir),
            )
        )
        downloaded.append(local_path)

    if args.extract:
        for p in downloaded:
            if p.suffix.lower() == ".zip":
                extract_zip(p, args.out_dir)
                if args.remove_zips:
                    p.unlink()
                    print(f"Removed archive to save space: {p.name}")

    print(f"\nDone! Raw validation data stored under: {args.out_dir.resolve()}")
    print(f"Next step:\n  python scripts/02_prepare_dataset.py --raw-dir {args.out_dir}")


if __name__ == "__main__":
    main()
