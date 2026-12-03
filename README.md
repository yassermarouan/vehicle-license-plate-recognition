# Vehicle & License Plate Recognition System (ALPR)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLOv8](https://img.shields.io/badge/Detection-YOLOv8-00FFFF)
![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-green)
![Starlette](https://img.shields.io/badge/Web%20UI-Starlette%20%2B%20Uvicorn-purple)
![SQLite](https://img.shields.io/badge/Storage-SQLite-lightgrey)

An end-to-end **Automatic License Plate Recognition (ALPR)** system built with **two-stage YOLOv8 detection**, **multi-variant EasyOCR consensus**, **regional plate validation (81 province codes)**, **ByteTrack video tracking**, a **custom Starlette web dashboard**, and **SQLite watchlist logging**.

---

## Overview

Single-stage vehicle-crop ALPR prototypes often pass an entire vehicle bounding box to OCR, causing non-plate text (brand badges, hood decals, or image watermarks) to be misread and failing on dark/inverted or two-line plates.

This project addresses those limitations with a modular three-stage pipeline:
1. **Stage 1 — Vehicle Detection & Tracking:** Detects `car`, `motorcycle`, `bus`, and `truck` via YOLOv8 (`yolov8s.pt`) and assigns persistent track IDs in video mode via ByteTrack.
2. **Stage 2 — Tight License Plate Localization:** Runs a dedicated YOLOv8 plate detector (`love671/yolov8-license-plate-detection`, cached to `models/plate_yolov8.pt`) on both the full frame and per-vehicle crops, with an OpenCV morphological contour fallback (`find_plate_candidates_cv`).
3. **Stage 3 — Multi-Variant OCR & Normalization:** Generates 4 complementary preprocessing variants (upscaling + CLAHE, raw RGB, normal Otsu, inverted Otsu), runs EasyOCR across them, picks the consensus winner, merges two-line plates, strips country badge artifacts, and resolves province codes (`01`–`81`).

---

## Key Features

- **Two-Stage Detection:** Localizes the exact license plate instead of feeding whole vehicles to OCR.
- **Handles Diverse Plate Styles:** Standard white/yellow plates, black-background plates (`19 TC 001`), blue official plates (`34 A 54811`), two-line plates (`34 BC 6585`), and custom/vanity plates (`UGH-IDK`).
- **Plate Parsing & Disambiguation:** Positional `O/0`, `I/1`, `B/8`, `S/5` disambiguation and automatic province lookup (`01`–`81`).
- **Video Tracking & Temporal Voting:** Stabilizes moving vehicle reads across video frames with ByteTrack and confidence-weighted voting.
- **Custom Web Dashboard:** Lightweight Starlette + Uvicorn backend with a responsive HTML/CSS/JS frontend, one-click sample testing, image/video upload, and plate crop previews.
- **Watchlist & Audit Logs:** SQLite-backed detection history with `AUTHORIZED`, `BLACKLIST`, and `VIP` alerts plus one-click CSV export.
- **CLI, Notebook & Reproducible Benchmark:** Includes a full CLI, an updated local Jupyter notebook, unit/API tests, and an automated accuracy/latency benchmark.

---

## Architecture

```mermaid
flowchart LR
    A[Image / Video Frame] --> B[Stage 1: YOLOv8 Vehicle Detector]
    B -->|ByteTrack IDs in Video| C[Stage 2: YOLOv8 Plate Detector + OpenCV Fallback]
    C --> D[Multi-Variant Preprocessing: CLAHE, Raw RGB, Otsu, Otsu-Inv]
    D --> E[EasyOCR + Variant Consensus Voting]
    E --> F[Multi-Line Merge & Plate Normalization]
    F --> G[Annotated Output + SQLite Watchlist Log]
```

---

## Benchmark Results

Evaluated across all 8 sample images (9 ground-truth plates) using `benchmark.py` (`yolov8s.pt` on CPU):

| Metric | Score |
| :--- | :---: |
| **Plate Localization Rate** | **100.0%** (9 / 9) |
| **Compact-Match Accuracy** *(ignoring spaces/hyphens)* | **100.0%** (9 / 9) |
| **Character Error Rate (CER)** | **0.0%** |
| **Exact-Match Accuracy** | **77.78%** (7 / 9) |
| **Standard & Official Regional Plate Exact-Match** | **100.0%** (5 / 5) |

<details>
<summary>Per-image breakdown from <code>outputs/benchmark_report.md</code></summary>

| Sample | Expected | Predicted | Confidence | Region | Exact | Compact |
| :--- | :--- | :--- | ---: | :--- | :---: | :---: |
| `car.jpg` | `E796 KOY` | `E796 KOY` | 0.994 | - | PASS | PASS |
| `car2.jpg` | `2 BE` | `2BE` | 1.000 | - | FAIL | PASS |
| `car2.jpg` | `NOT 2B` | `NOT-2B` | 0.643 | - | FAIL | PASS |
| `carr.jpg` | `UGH-IDK` | `UGH-IDK` | 0.675 | - | PASS | PASS |
| `audi plaka.jpg` | `34 EP 0095` | `34 EP 0095` | 0.973 | Istanbul | PASS | PASS |
| `ozel-plaka.jpg` | `34 BC 6585` | `34 BC 6585` | 1.000 | Istanbul | PASS | PASS |
| `siyah-plaka.jpg` | `19 TC 001` | `19 TC 001` | 0.996 | Corum | PASS | PASS |
| `togg.jpg` | `33 TC 064` | `33 TC 064` | 0.929 | Mersin | PASS | PASS |
| `trafikcar.jpg` | `34 A 54811` | `34 A 54811` | 0.987 | Istanbul | PASS | PASS |

</details>

---

## Project Structure

```text
vehicle-license-plate-recognition/
├── alpr/
│   ├── __init__.py          # Lazy package exports
│   ├── detector.py          # Two-stage YOLO + EasyOCR + ByteTrack video pipeline
│   ├── plates.py            # Multi-line merge, regex/disambiguation & province lookup
│   ├── preprocess.py        # CLAHE, Otsu/inverted variants & OpenCV contour fallback
│   └── storage.py           # SQLite detection logs & watchlist management
├── web/
│   └── index.html           # Web dashboard UI (Image, Video, Logs & Watchlist tabs)
├── samples/                 # 8 sample vehicle & license plate test images
├── docs/
│   ├── reports/             # Project reports (.docx, .pdf)
│   └── presentation/        # Presentation slides (.pptx) & speaker notes (.docx)
├── tests/
│   ├── test_plates.py       # Normalization, disambiguation & multi-line unit tests
│   ├── test_storage.py      # SQLite watchlist & logging unit tests
│   └── test_api.py          # Starlette endpoint integration tests
├── outputs/
│   ├── benchmark_report.md  # Markdown summary of benchmark metrics
│   └── benchmark_results.json
├── app.py                   # Starlette + Uvicorn web server
├── cli.py                   # Command-line interface for images, folders & videos
├── benchmark.py             # Reproducible evaluation runner
├── car_plate.ipynb          # Local Jupyter notebook demo
├── requirements.txt
└── .gitignore
```

---

## Installation

```powershell
# 1. Clone the repository
git clone https://github.com/yassermarouan/vehicle-license-plate-recognition.git
cd vehicle-license-plate-recognition

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** On first run, `yolov8s.pt`, the HuggingFace plate detector (`love671/yolov8-license-plate-detection`), and EasyOCR weights are downloaded automatically and cached locally.

---

## Usage

### 1. Launch the Web Dashboard
```powershell
python app.py
```
Open **http://127.0.0.1:8000** in your browser to:
- Test any of the 8 sample images with one click or upload your own photo
- Process `.mp4` / `.avi` / `.mov` videos with ByteTrack vehicle tracking
- Manage `AUTHORIZED`, `BLACKLIST`, and `VIP` plates and export SQLite logs as CSV

### 2. Command-Line Interface (`cli.py`)
```powershell
# Single image + save to SQLite log
python cli.py --input "samples/car.jpg" --log-db

# Batch process the entire samples folder
python cli.py --input "samples" --output-dir "outputs"

# Process a video file (run OCR every 3 frames)
python cli.py --input "path/to/traffic.mp4" --ocr-interval 3 --max-frames 300 --log-db
```

### 3. Python API
```python
from alpr import ALPRPipeline

pipeline = ALPRPipeline(vehicle_model_path="yolov8s.pt")
result = pipeline.detect_image("samples/car.jpg")

for det in result.detections:
    print(det.text, f"{det.confidence:.2%}", det.parsed.province_name if det.parsed else None)
```

### 4. Run Tests & Benchmark
```powershell
# Run all unit & API tests (8 tests)
python -m unittest discover -s tests -v

# Re-run full accuracy & latency benchmark
python benchmark.py
```

---

## Web API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web dashboard (`web/index.html`) |
| `GET` | `/api/samples` | Lists available test images in `samples/` |
| `POST` | `/api/detect/image` | Detects vehicles/plates from uploaded image or `sample_name` |
| `POST` | `/api/detect/video` | Tracks vehicles and stabilizes plate reads across video frames |
| `GET` / `DELETE` | `/api/logs` | Fetches or clears SQLite detection history |
| `GET` | `/api/logs/csv` | Downloads detection logs as CSV |
| `GET` / `POST` | `/api/watchlist` | Lists or adds/updates `AUTHORIZED`, `BLACKLIST`, or `VIP` plates |
| `DELETE` | `/api/watchlist/{plate}` | Removes a plate from the watchlist |
