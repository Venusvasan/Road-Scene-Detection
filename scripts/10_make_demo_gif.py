"""Create a compact README-ready GIF from a tracked video clip (or BDD100K frame folder).

Usage:
    python scripts/10_make_demo_gif.py \
        --source outputs/tracked_clip.mp4 \
        --output assets/tracked_demo.gif \
        --width 720 --fps 5 --max-frames 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a tracked clip to a lightweight GIF for README.")
    parser.add_argument("--source", type=Path, required=True, help="Input video file (.mp4)")
    parser.add_argument("--output", type=Path, default=Path("assets/tracked_demo.gif"))
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=50)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.source}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    frames = []
    while len(frames) < args.max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        scale = args.width / w
        resized = cv2.resize(frame, (args.width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        raise SystemExit("No frames extracted for GIF.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(args.output), frames, fps=args.fps, loop=0)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved GIF ({len(frames)} frames, {size_mb:.2f} MB) -> {args.output}")


if __name__ == "__main__":
    main()
