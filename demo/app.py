"""Streamlit interactive demo for YOLOv8 road-scene detection + multi-object tracking.

Run locally:
    streamlit run demo/app.py

Features:
- Upload a short driving clip (.mp4/.avi/.mov) or pick a local clip from `assets/`.
- Choose model runtime/precision (auto-discovers available weights in `models/`).
- Choose tracker (`bytetrack`, `botsort`, `bytetrack_bdd5fps`, `botsort_bdd5fps`).
- Shows annotated output video with track IDs, class labels, per-frame latency
  (P50, P99), end-to-end FPS, and unique track count.
- Includes BDD100K data license notice.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_COLORS_BGR, ID_TO_CLASS


def discover_models() -> Dict[str, Path]:
    """Discover available local PyTorch / OpenVINO / TensorRT models."""
    found: Dict[str, Path] = {}
    search_roots = [PROJECT_ROOT / "models", PROJECT_ROOT / "models" / "exported"]
    for root in search_roots:
        if not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix.lower() in (".pt", ".engine"):
                found[p.name] = p
            elif p.is_dir() and any(p.glob("*.xml")):
                found[f"{p.name} (OpenVINO)"] = p
    if not found:
        # Fallback placeholder so users can still test the pipeline with pretrained COCO weights
        found["yolov8s.pt (auto-download COCO demo)"] = Path("yolov8s.pt")
    return found


def discover_sample_clips() -> List[Path]:
    assets_dir = PROJECT_ROOT / "assets"
    if not assets_dir.exists():
        return []
    return sorted([p for p in assets_dir.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mov")])


def resolve_tracker(name: str) -> str:
    custom = PROJECT_ROOT / "configs" / "trackers" / f"{name}.yaml"
    if custom.exists():
        return str(custom.resolve())
    return f"{name}.yaml"


def run_tracking_on_video(
    video_path: Path,
    model_path: Path,
    tracker_key: str,
    conf: float,
    imgsz: int,
    max_frames: int,
    progress_bar,
):
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    tracker_yaml = resolve_tracker(tracker_key)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 5.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    limit = min(total_est, max_frames) if max_frames > 0 else total_est

    out_file = Path(tempfile.mkdtemp()) / "tracked_output.mp4"
    # Use mp4v for broad compatibility; Streamlit plays H.264 best if ffmpeg is installed
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, fps_in, (width, height))

    latencies_ms: List[float] = []
    unique_ids = set()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or (max_frames > 0 and frame_idx >= max_frames):
            break

        t0 = time.perf_counter()
        results = model.track(
            source=frame,
            tracker=tracker_yaml,
            persist=True,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        boxes = results[0].boxes
        n_active = 0
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.int().cpu().numpy()
            ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [-1] * len(xyxy)

            for (x1, y1, x2, y2), score, cls_id, tid in zip(xyxy, confs, clss, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                color = CLASS_COLORS_BGR.get(int(cls_id), (0, 220, 0))
                cls_name = ID_TO_CLASS.get(int(cls_id), str(int(cls_id))) if len(model.names) == 8 else model.names.get(int(cls_id), str(int(cls_id)))
                label = f"ID {tid} | {cls_name} {score:.2f}" if tid >= 0 else f"{cls_name} {score:.2f}"
                if tid >= 0:
                    unique_ids.add(int(tid))
                n_active += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, label, (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
                )

        hud = f"{tracker_key} | {dt_ms:.1f} ms ({1000.0 / max(dt_ms, 1e-6):.1f} FPS) | active: {n_active}"
        cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        frame_idx += 1
        if limit > 0:
            progress_bar.progress(min(1.0, frame_idx / limit))

    cap.release()
    writer.release()

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    stats = {
        "frames": frame_idx,
        "unique_tracks": len(unique_ids),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps_mean": float(1000.0 / np.mean(arr)) if np.mean(arr) > 0 else 0.0,
    }
    return out_file, stats


def main() -> None:
    st.set_page_config(page_title="Road-Scene Detection & MOT", layout="wide")
    st.title("Road-Scene Detection & Multi-Object Tracking")
    st.caption(
        "YOLOv8 + ByteTrack / BoT-SORT with OpenVINO & TensorRT optimization | "
        "Dataset: BDD100K MOT 2020 (educational, research & non-commercial license)"
    )

    models = discover_models()
    sample_clips = discover_sample_clips()

    with st.sidebar:
        st.header("Configuration")
        model_label = st.selectbox("Model / Precision", list(models.keys()))
        tracker_key = st.selectbox(
            "Tracker",
            ["bytetrack", "botsort", "bytetrack_bdd5fps", "botsort_bdd5fps"],
        )
        conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
        imgsz = st.select_slider("Inference image size", options=[320, 480, 640], value=640)
        max_frames = st.number_input("Max frames to process (0 = all)", min_value=0, max_value=2000, value=150, step=25)
        st.info("Tip: For Streamlit Cloud, keep clips short and use OpenVINO FP16/INT8 or YOLOv8n/s.")

    input_path: Path | None = None
    col_left, col_right = st.columns(2)
    with col_left:
        uploaded = st.file_uploader("Upload a short driving video", type=["mp4", "avi", "mov"])
        if uploaded is not None:
            tmp_in = Path(tempfile.mkdtemp()) / uploaded.name
            tmp_in.write_bytes(uploaded.read())
            input_path = tmp_in
    with col_right:
        if sample_clips:
            choice = st.selectbox("Or select a sample clip", ["(none)"] + [p.name for p in sample_clips])
            if input_path is None and choice != "(none)":
                input_path = PROJECT_ROOT / "assets" / choice
        else:
            st.caption("No sample clips found in `assets/` — upload your own short `.mp4` clip.")

    if input_path is not None and st.button("Run Detection & Tracking", type="primary"):
        bar = st.progress(0.0, text="Running inference & tracking...")
        with st.spinner("Processing video frames..."):
            out_video, stats = run_tracking_on_video(
                video_path=input_path,
                model_path=models[model_label],
                tracker_key=tracker_key,
                conf=conf,
                imgsz=imgsz,
                max_frames=int(max_frames),
                progress_bar=bar,
            )
        bar.empty()

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Frames", stats["frames"])
        m2.metric("Unique Tracks", stats["unique_tracks"])
        m3.metric("P50 Latency", f"{stats['p50_ms']:.1f} ms")
        m4.metric("P99 Latency", f"{stats['p99_ms']:.1f} ms")
        m5.metric("End-to-End FPS", f"{stats['fps_mean']:.2f}")

        st.video(str(out_video))
        st.download_button(
            "Download tracked video",
            data=out_video.read_bytes(),
            file_name=f"tracked_{tracker_key}.mp4",
            mime="video/mp4",
        )


if __name__ == "__main__":
    main()
