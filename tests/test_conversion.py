"""Unit tests for BDD100K MOT conversion, class mapping, split leakage, and TrackEval formatting.

Runs with stdlib `unittest` (no extra deps required):
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.classes import CLASS_NAMES, CLASS_TO_ID, IGNORE_CATEGORIES, resolve_category
from scripts.utils.bdd_io import (
    box2d_to_yolo,
    build_scalabel_frame_prediction,
    extract_yolo_lines_from_frame,
    yolo_to_xyxy,
)


class TestClassMapping(unittest.TestCase):
    def test_eight_official_bdd_classes(self) -> None:
        self.assertEqual(len(CLASS_NAMES), 8)
        self.assertEqual(
            CLASS_NAMES,
            ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"],
        )

    def test_ignore_categories_return_none(self) -> None:
        for cat in IGNORE_CATEGORIES:
            self.assertIsNone(resolve_category(cat))
            self.assertIsNone(resolve_category(cat.upper()))

    def test_aliases_resolve_cleanly(self) -> None:
        self.assertEqual(resolve_category("person"), "pedestrian")
        self.assertEqual(resolve_category("motor"), "motorcycle")
        self.assertEqual(resolve_category("bike"), "bicycle")

    def test_unknown_category_returns_none(self) -> None:
        self.assertIsNone(resolve_category("traffic light"))
        self.assertIsNone(resolve_category("lane marking"))


class TestBoxConversion(unittest.TestCase):
    def test_box2d_to_yolo_roundtrip(self) -> None:
        x1, y1, x2, y2 = 100.0, 200.0, 340.0, 440.0
        img_w, img_h = 1280, 720
        cx, cy, w, h = box2d_to_yolo(x1, y1, x2, y2, img_w, img_h)  # type: ignore[misc]

        self.assertAlmostEqual(cx, 220.0 / 1280.0, places=6)
        self.assertAlmostEqual(cy, 320.0 / 720.0, places=6)
        self.assertAlmostEqual(w, 240.0 / 1280.0, places=6)
        self.assertAlmostEqual(h, 240.0 / 720.0, places=6)

        rx1, ry1, rx2, ry2 = yolo_to_xyxy(cx, cy, w, h, img_w, img_h)
        self.assertAlmostEqual(rx1, x1, places=4)
        self.assertAlmostEqual(ry1, y1, places=4)
        self.assertAlmostEqual(rx2, x2, places=4)
        self.assertAlmostEqual(ry2, y2, places=4)

    def test_clips_out_of_bounds_box(self) -> None:
        res = box2d_to_yolo(-20, -10, 100, 100, 1280, 720, clip=True)
        self.assertIsNotNone(res)
        cx, cy, w, h = res  # type: ignore[misc]
        self.assertAlmostEqual(w, 100.0 / 1280.0, places=6)
        self.assertAlmostEqual(h, 100.0 / 720.0, places=6)

    def test_rejects_degenerate_box(self) -> None:
        self.assertIsNone(box2d_to_yolo(50, 50, 50, 100, 1280, 720))
        self.assertIsNone(box2d_to_yolo(100, 50, 50, 100, 1280, 720))
        self.assertIsNone(box2d_to_yolo(1300, 50, 1400, 100, 1280, 720, clip=True))


class TestScalabelExtraction(unittest.TestCase):
    def test_extracts_kept_and_skips_ignored_and_unknown(self) -> None:
        frame = {
            "name": "abc-0000001.jpg",
            "videoName": "abc",
            "frameIndex": 0,
            "labels": [
                {
                    "id": "1",
                    "category": "car",
                    "attributes": {"crowd": False},
                    "box2d": {"x1": 100, "y1": 200, "x2": 300, "y2": 400},
                },
                {
                    "id": "2",
                    "category": "other vehicle",
                    "box2d": {"x1": 0, "y1": 0, "x2": 50, "y2": 50},
                },
                {
                    "id": "3",
                    "category": "trailer",
                    "box2d": {"x1": 0, "y1": 0, "x2": 50, "y2": 50},
                },
                {
                    "id": "4",
                    "category": "pedestrian",
                    "attributes": {"Crowd": True},
                    "box2d": {"x1": 10, "y1": 10, "x2": 30, "y2": 60},
                },
                {
                    "id": "5",
                    "category": "unknown_thing",
                    "box2d": {"x1": 10, "y1": 10, "x2": 30, "y2": 60},
                },
            ],
        }
        lines, stats = extract_yolo_lines_from_frame(frame, 1280, 720, skip_crowd=True)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(f"{CLASS_TO_ID['car']} "))
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["ignored_cat"], 2)
        self.assertEqual(stats["skipped_crowd"], 1)
        self.assertEqual(stats["unknown_cat"], 1)

    def test_scalabel_prediction_schema(self) -> None:
        pred = build_scalabel_frame_prediction(
            video_name="b1c9c847-3bda4659",
            frame_name="b1c9c847-3bda4659-0000001.jpg",
            frame_index=0,
            detections=[
                {
                    "track_id": 7,
                    "category": "car",
                    "score": 0.912345,
                    "x1": 10.123,
                    "y1": 20.456,
                    "x2": 110.789,
                    "y2": 120.321,
                }
            ],
        )
        self.assertEqual(pred["videoName"], "b1c9c847-3bda4659")
        self.assertEqual(pred["frameIndex"], 0)
        self.assertEqual(len(pred["labels"]), 1)
        lbl = pred["labels"][0]
        self.assertEqual(lbl["id"], "7")
        self.assertEqual(lbl["category"], "car")
        self.assertIn("x1", lbl["box2d"])
        self.assertIn("x2", lbl["box2d"])
        self.assertIn("y1", lbl["box2d"])
        self.assertIn("y2", lbl["box2d"])


if __name__ == "__main__":
    unittest.main()
