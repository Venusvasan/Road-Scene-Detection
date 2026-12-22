"""Pure OpenVINO Runtime video inference CLI (NO PyTorch or Ultralytics dependency).

Demonstrates lightweight CPU deployment using only `openvino`, `opencv-python`, and `numpy`.

Usage:
    python scripts/09_infer_openvino_cli.py \
        --model models/exported/best_openvino_int8/best.xml \
        --source path/to/clip.mp4 \
        --output outputs/demo_openvino.mp4 \
        --conf 0.25 --iou 0.45 --imgsz 640
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_COLORS_BGR, ID_TO_CLASS


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio (YOLOv8 compatible)."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


def postprocess_yolov8(
    raw_output: np.ndarray,
    ratio: float,
    pad: Tuple[float, float],
    orig_shape: Tuple[int, int],
    conf_thresh: float,
    iou_thresh: float,
) -> List[Tuple[int, int, int, int, float, int]]:
    """Decode raw YOLOv8 output tensor [1, 4+C, N] into (x1, y1, x2, y2, score, cls_id)."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # -> [N, 4+C]

    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]

    keep = scores >= conf_thresh
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    # Convert cx, cy, w, h -> x, y, w, h for cv2.dnn.NMSBoxes
    x = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
    y = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
    w = boxes_xywh[:, 2]
    h = boxes_xywh[:, 3]
    nms_boxes = np.stack([x, y, w, h], axis=1).tolist()

    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []

    orig_h, orig_w = orig_shape
    dw, dh = pad
    detections: List[Tuple[int, int, int, int, float, int]] = []
    for idx in np.asarray(indices).flatten():
        bx, by, bw, bh = nms_boxes[idx]
        x1 = int(np.clip((bx - dw) / ratio, 0, orig_w - 1))
        y1 = int(np.clip((by - dh) / ratio, 0, orig_h - 1))
        x2 = int(np.clip((bx + bw - dw) / ratio, 0, orig_w - 1))
        y2 = int(np.clip((by + bh - dh) / ratio, 0, orig_h - 1))
        detections.append((x1, y1, x2, y2, float(scores[idx]), int(cls_ids[idx])))
    return detections


def find_xml(model_path: Path) -> Path:
    if model_path.is_file() and model_path.suffix.lower() == ".xml":
        return model_path
    xmls = sorted(model_path.glob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"No OpenVINO .xml file found in {model_path}")
    return xmls[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure OpenVINO Runtime YOLOv8 video inference (zero PyTorch).")
    parser.add_argument("--model", type=Path, required=True, help="Path to OpenVINO .xml or exported folder")
    parser.add_argument("--source", type=Path, required=True, help="Input video file (.mp4/.avi)")
    parser.add_argument("--output", type=Path, default=Path("outputs/openvino_cli_out.mp4"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="CPU", help="OpenVINO device (CPU, GPU, AUTO)")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = process full video")
    args = parser.parse_args()

    import openvino as ov

    xml_path = find_xml(args.model)
    core = ov.Core()
    ov_model = core.read_model(str(xml_path))
    compiled = core.compile_model(ov_model, args.device)
    infer_req = compiled.create_infer_request()
    output_layer = compiled.output(0)

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 5.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.output), fourcc, fps_in, (width, height))

    latencies_ms: List[float] = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or (args.max_frames > 0 and frame_idx >= args.max_frames):
            break

        t0 = time.perf_counter()
        padded, ratio, pad = letterbox(frame, (args.imgsz, args.imgsz))
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        raw = infer_req.infer({0: blob})[output_layer]
        dets = postprocess_yolov8(raw, ratio, pad, (height, width), args.conf, args.iou)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        for x1, y1, x2, y2, score, cls_id in dets:
            color = CLASS_COLORS_BGR.get(cls_id, (0, 255, 0))
            name = ID_TO_CLASS.get(cls_id, str(cls_id))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, f"{name} {score:.2f}", (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )

        hud = f"OpenVINO {args.device} | {dt_ms:.1f} ms ({1000.0 / max(dt_ms, 1e-6):.1f} FPS) | {len(dets)} dets"
        cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        print(
            f"Processed {frame_idx} frames (no PyTorch) -> {args.output}\n"
            f"  P50: {np.percentile(arr, 50):.2f} ms | P99: {np.percentile(arr, 99):.2f} ms | "
            f"FPS(mean): {1000.0 / np.mean(arr):.2f}"
        )


if __name__ == "__main__":
    main()
