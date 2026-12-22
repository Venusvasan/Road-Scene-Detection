# Video-Level Split Lists

When you run `scripts/02_prepare_dataset.py`, it writes deterministic, reproducible
video-ID split files here (sorted, seeded with `--seed 42`):

- `train_videos.txt` (140 videos)
- `val_videos.txt`   (30 videos)
- `test_videos.txt`  (30 videos — held out for final detection mAP & TrackEval MOT metrics)
- `split_summary.json` (seed, frame counts, per-class box counts, overlap check)

Commit these small text/JSON files to git (they contain only video hash IDs, no images
or annotations) so anyone can reproduce your exact split.
