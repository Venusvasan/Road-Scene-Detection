# Road-Scene Detection & Multi-Object Tracking (YOLOv8 + OpenVINO + TensorRT)

Real-time road-scene object detection and multi-object tracking pipeline built on **BDD100K MOT 2020** (validation split, 200 driving videos at 5 fps, 1280×720), fine-tuned with **YOLOv8s**, tracked with **ByteTrack** and **BoT-SORT**, evaluated with **TrackEval**, and optimised with **OpenVINO** (FP32 / FP16 / INT8) and optional **TensorRT** (FP16 / INT8).

> **Data Licence Notice:** BDD100K data is **not** included in this repository. It is downloaded separately from the unofficial Hugging Face mirror [`dronefreak/BDD100K-MOT`](https://huggingface.co/datasets/dronefreak/BDD100K-MOT) and governed by the [BDD100K Data License](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) (educational, research, and not-for-profit use only). See [DATA_LICENSE.md](DATA_LICENSE.md).

## Problem Statement

Detect 8 BDD100K MOT road-scene classes (`pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`) in driving video, maintain stable object IDs across frames, and measure both **accuracy** and **latency/throughput** across PyTorch, OpenVINO (FP32/FP16/INT8) on CPU, and optional TensorRT (FP16/INT8) on NVIDIA T4.

> *Note on frame rate:* BDD100K MOT videos are sampled at **5 fps** (200 ms between frames vs. 33 ms at 30 fps). Objects move significantly farther between consecutive frames, leading to higher ID-switch rates than 30 fps tracking benchmarks.

## Dataset & Split Strategy

- **Source:** `dronefreak/BDD100K-MOT` (validation split: 200 videos, 39,973 frames, ~5.0 GB images + ~172 MB labels).
- **Split strictly by video (never by frame):**
  - `train`: 140 videos
  - `val`: 30 videos (training validation)
  - `test`: 30 videos (held out for final mAP and TrackEval tracking evaluation)
- Exact video ID lists are saved reproducibly in `configs/splits/` (`--seed 42`).
- **Ignored categories:** `other person`, `other vehicle`, `trailer` (matching official BDD100K MOT evaluation).
- **Box format check:** Scalabel JSONs store `box2d` as pixel corners `(x1, y1, x2, y2)` — NOT COCO `[x, y, w, h]`. Run `scripts/03_visualize_labels.py` to visually inspect 20 converted frames before training.

## Project Structure

```text
Road-Scene-Detection/
├── configs/
│   ├── classes.py                    # Single source of truth for 8 BDD100K MOT classes
│   ├── bdd_mot.yaml                  # Ultralytics dataset YAML
│   ├── splits/                       # Reproducible 140/30/30 video-level split lists
│   └── trackers/                     # 5 fps-tuned ByteTrack & BoT-SORT configs
├── scripts/
│   ├── 01_download_bdd_mot.py        # Downloads only the val split from Hugging Face
│   ├── 02_prepare_dataset.py         # Video-level split + Scalabel JSON -> YOLO txt
│   ├── 03_visualize_labels.py        # Draws converted YOLO boxes on 20 sample frames
│   ├── 04_train.py                   # Fine-tunes YOLOv8s/n & evaluates on test split
│   ├── 05_export_and_val.py          # Exports OpenVINO/TensorRT (`quantize=`) & checks mAP
│   ├── 06_track_and_export_mot.py    # Frame-by-frame tracking (fresh state per video)
│   ├── 07_eval_trackeval.py          # Runs TrackEval (HOTA, MOTA, IDF1, IDSW)
│   ├── 08_benchmark.py               # Warmup=10, >=200 frames, bs=1, P50/P99/FPS/MB
│   ├── 09_infer_openvino_cli.py      # Pure OpenVINO Runtime CLI (zero PyTorch dep)
│   ├── 10_make_demo_gif.py           # Generates compact tracked clip GIF for README
│   └── utils/                        # Scalabel parser, YOLO helpers, system info
├── notebooks/
│   └── colab_train_and_tensorrt.ipynb
├── demo/
│   └── app.py                        # Streamlit video demo
└── tests/
    └── test_conversion.py            # Stdlib unit tests for conversion & schemas
```

## Quickstart

### 1. Environment Setup (Recommended: Python 3.11 or 3.12)

```bash
pip install -r requirements.txt
```

Run unit tests right away:

```bash
python -m unittest discover -s tests -v
```

### 2. Download & Prepare BDD100K MOT Validation Split

```bash
# Inspect Hugging Face files first without downloading ~5 GB
python scripts/01_download_bdd_mot.py --dry-run

# Download validation split (unpacked frames + Scalabel JSON labels, no zip extraction needed)
python scripts/01_download_bdd_mot.py --out-dir data/raw_bdd_mot

# Convert Scalabel JSON -> YOLO txt with strict 140/30/30 video-level split
python scripts/02_prepare_dataset.py --raw-dir data/raw_bdd_mot \
    --images-dir data/raw_bdd_mot/data/images/track/val \
    --labels-dir data/raw_bdd_mot/data/labels/box_track_20/val \
    --out-dir data/bdd_mot_yolo --seed 42

# Visually inspect 20 converted frames (check outputs/label_checks/contact_sheet_train.jpg)
python scripts/03_visualize_labels.py --data-dir data/bdd_mot_yolo --split train --num-samples 20
```

### 3. Train YOLOv8s (Colab T4 GPU)

Open [`notebooks/colab_train_and_tensorrt.ipynb`](notebooks/colab_train_and_tensorrt.ipynb) on Google Colab (T4 GPU), or run:

```bash
python scripts/04_train.py --model yolov8s.pt --data configs/bdd_mot.yaml --epochs 40 --imgsz 640 --batch 16 --device 0
```

### 4. Track & Score with TrackEval

```bash
python scripts/06_track_and_export_mot.py --weights models/best.pt --raw-dir data/raw_bdd_mot --tracker bytetrack --tracker-name ByteTrack_YOLOv8s
python scripts/06_track_and_export_mot.py --weights models/best.pt --raw-dir data/raw_bdd_mot --tracker botsort --tracker-name BoTSORT_YOLOv8s

git clone https://github.com/JonathonLuiten/TrackEval.git
python scripts/07_eval_trackeval.py --trackeval-dir TrackEval --gt-folder data/bdd_mot_yolo/trackeval_gt_test --trackers-folder outputs/tracking --trackers ByteTrack_YOLOv8s BoTSORT_YOLOv8s
```

### 5. Export & Benchmark (OpenVINO CPU + Optional TensorRT T4)

INT8 calibration strictly uses **training images** via a temporary calibration YAML created inside `scripts/05_export_and_val.py`.

```bash
# Laptop CPU (OpenVINO FP32 / FP16 / INT8)
python scripts/05_export_and_val.py --weights models/best.pt --data configs/bdd_mot.yaml --targets openvino_fp32 openvino_fp16 openvino_int8
python scripts/08_benchmark.py --images-dir data/bdd_mot_yolo/images/test \
    --models pytorch_fp32=models/best.pt \
             openvino_fp32=models/exported/best_openvino_fp32 \
             openvino_fp16=models/exported/best_openvino_fp16 \
             openvino_int8=models/exported/best_openvino_int8 \
    --device cpu --warmup 10 --num-frames 200
```

Pure OpenVINO Runtime inference without PyTorch or Ultralytics:

```bash
python scripts/09_infer_openvino_cli.py --model models/exported/best_openvino_int8 --source path/to/clip.mp4 --output outputs/demo_ov.mp4
```

### 6. Run Interactive Streamlit Demo

```bash
streamlit run demo/app.py
```

## Results & Benchmarks *(measured numbers only)*

**Training Summary (Tesla T4, `yolov8s.pt`, 30 epochs, `imgsz=640`, `batch=16`):**
- Total training time: **3 hrs 29 min** (`12,573 s`) on `140` train videos (`27,831` frames, `325,462` boxes).
- Validation mAP peaked around **epochs 13–16** (`val mAP@0.5 ≈ 0.324–0.329`, `val mAP@0.5:0.95 ≈ 0.189`), then val loss crept up (`1.07 → 1.09`) while train loss kept dropping (`1.01 → 0.90`). The saved `best.pt` checkpoint was selected rather than epoch 30.
- Full held-out **test split** (`30` videos, `6,073` frames, `62,649` boxes; note `train` and `motorcycle` had `0` boxes in this random test split, so metrics average over the 6 present classes): **`mAP@0.5 = 0.4571`**, **`mAP@0.5:0.95 = 0.2845`**, Precision `0.5967`, Recall `0.4194`.

**Detection & Speed Comparison (`imgsz=640`, `batch=1`, `warmup=10`, `200` real test frames, includes pre/post-processing):**

> *Accuracy note:* CPU precision comparisons (`PyTorch FP32`, `OpenVINO FP32 / FP16 / INT8`) are evaluated apples-to-apples on the **exact same 600-frame stratified held-out test subset** (20 evenly spaced frames × all 30 test videos). OpenVINO INT8 was calibrated strictly on a **300-image training subset** (zero val/test leakage).

| Runtime | Precision | Hardware | mAP@0.5 | mAP@0.5:0.95 | P50 ms | P99 ms | FPS (mean) | Size MB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch | FP32 | Tesla T4 *(full 6,073 test)* | 0.4571 | 0.2845 | — | — | — | 21.46 |
| PyTorch | FP32 | AMD Ryzen 5 5600H *(test_600)* | 0.4643 | 0.2872 | 126.57 | 207.94 | 7.52 | 21.46 |
| OpenVINO | FP32 | AMD Ryzen 5 5600H *(test_600)* | 0.4717 | 0.2900 | 151.43 | 221.22 | 6.41 | 42.77 |
| OpenVINO | FP16 | AMD Ryzen 5 5600H *(test_600)* | 0.4718 | 0.2896 | 139.62 | 208.22 | 6.89 | 21.57 |
| **OpenVINO** | **INT8** | **AMD Ryzen 5 5600H *(test_600)*** | **0.4666** | **0.2854** | **71.23** | **102.55** | **13.54** | **11.21** |
| TensorRT (optional) | FP16 | NVIDIA T4 | — | — | — | — | — | — |
| TensorRT (optional) | INT8 | NVIDIA T4 | — | — | — | — | — | — |

**Key Takeaways:**
- **OpenVINO INT8 on AMD Ryzen 5 5600H** delivers a **`1.80×` speedup over PyTorch FP32** (`7.52 → 13.54 FPS`, **`2.11×` over OpenVINO FP32**), cuts **P99 latency in half** (`207.94 → 102.55 ms`), shrinks model size from `21.46 MB` (`42.77 MB` OV FP32) to **`11.21 MB`**, and drops only **`0.0018` `mAP@0.5:0.95`** vs PyTorch FP32 (`-0.0046` vs OV FP32).
- On a non-Intel **AMD Zen 3** CPU (no AVX-512/AMX), OpenVINO FP32/FP16 alone ran slightly slower than PyTorch CPU — **INT8 quantization** is what unlocked the speedup.
- **Pure OpenVINO Runtime CLI (zero PyTorch/Ultralytics):** `75` frames of `b1d22ed6-f1cac061` ran at **`70.40 ms` P50**, **`131.42 ms` P99**, **`13.29 FPS`** (`~2.65×` real-time for BDD100K's 5 fps video).
- **End-to-end Detection + ByteTrack (OpenVINO INT8, CPU):** `78.08 ms` P50 (`~12.8 FPS` median; ByteTrack adds only `~6.8 ms` over detection-only).

**Per-Class Test Accuracy (`test_600` stratified subset, 6 present classes):**

| Class | PyTorch FP32 mAP@0.5 | OpenVINO INT8 mAP@0.5 | PyTorch FP32 mAP@0.5:0.95 | OpenVINO INT8 mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| car | 0.7256 | 0.7239 | 0.4899 | 0.4815 |
| bus | 0.5722 | 0.5592 | 0.4214 | 0.4021 |
| pedestrian | 0.5425 | 0.5392 | 0.2750 | 0.2755 |
| bicycle | 0.3761 | 0.3948 | 0.1981 | 0.2014 |
| rider | 0.2950 | 0.2939 | 0.1430 | 0.1481 |
| truck | 0.2744 | 0.2889 | 0.1960 | 0.2037 |

**Tracking Evaluation (Official TrackEval BDD100K, 30 Held-Out Test Videos, 6,073 Frames, 60,015 GT Boxes, 2,461 GT Tracks, 5 fps):**

Evaluated with **OpenVINO INT8** on `AMD Ryzen 5 5600H` (fresh tracker state per video, `cls_comb_det_av` detection-weighted overall metrics):

| Tracker | Config | HOTA | MOTA | IDF1 | ID Switches | End-to-End FPS | ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|
| ByteTrack | `bytetrack.yaml` | 41.15 | 38.32 | 48.24 | 2,516 | **12.23** | **81.76** |
| **BoT-SORT** | **`botsort.yaml`** | **48.82** | **45.57** | **57.04** | **1,349** | 9.86 | 101.39 |

**Per-Category Tracking Breakdown (`ByteTrack` → `BoT-SORT`):**

| Category | HOTA | MOTA | IDF1 | ID Switches |
|---|---:|---:|---:|---:|
| `car` *(47,834 GT boxes)* | 44.46 → **52.79** | 44.59 → **52.11** | 52.86 → **62.24** | 1,976 → **959** (−51.5%) |
| `pedestrian` *(7,696 GT boxes)* | 18.55 → **25.13** | 12.84 → **22.47** | 21.09 → **31.56** | 473 → **312** (−34.0%) |

**Key Tracking Finding:**
- **BoT-SORT cuts ID switches by `46.4%`** (`2,516 → 1,349`), boosts **HOTA by `+7.67`**, **MOTA by `+7.25`**, and **IDF1 by `+8.80`** at a cost of only **`+19.6 ms/frame`** (still **`~2×` real-time** for BDD100K's 5 fps video).
- Because BDD100K is captured from a moving dashcam at **5 fps** (200 ms between frames vs. 33 ms at 30 fps), **sparse optical flow camera motion compensation (GMC)** in BoT-SORT dramatically outperforms ByteTrack's constant-velocity-only matching.
- Pedestrian tracking lags cars primarily due to **lower detection recall** on small/distant/shadowed pedestrians (`25.2%–32.9%` CLR recall vs. `54.7%–59.4%` for cars).

## Reusing This Pipeline for Factory Safety (PPE)

The same detection → tracking → OpenVINO optimization pipeline can be retrained directly on a Construction Site Safety PPE dataset (e.g., hardhats, safety vests) by swapping `configs/classes.py` and the dataset YAML.

## Licences

- **Code:** [MIT License](LICENSE)
- **Ultralytics YOLOv8:** AGPL-3.0
- **BDD100K MOT Data:** Educational, research, and not-for-profit use only ([DATA_LICENSE.md](DATA_LICENSE.md))
