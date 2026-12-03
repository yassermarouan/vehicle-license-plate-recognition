# Enhanced Vehicle & License Plate Recognition (ALPR)

This project upgrades the prototype notebook ([car_plate.ipynb](car_plate.ipynb)) into a modular, local, two-stage ALPR system with Turkish plate intelligence, video tracking, SQLite logging, and an interactive Streamlit UI.

## Key Enhancements
1. **Two-Stage Detection (`alpr/detector.py`)**:
   - **Stage 1:** YOLOv8 detects `car`, `motorcycle`, `bus`, and `truck` (fixing the invalid `"vehicle"` COCO label check).
   - **Stage 2:** A dedicated YOLOv8 license-plate model (`love671/yolov8-license-plate-detection`, cached in `models/plate_yolov8.pt`) localizes the exact plate bounding box, with an OpenCV morphological fallback (`find_plate_candidates_cv`).
2. **Adaptive Multi-Variant OCR (`alpr/preprocess.py`)**:
   - Replaces the rigid `THRESH_BINARY_INV` (`128`) threshold with upscaling, CLAHE contrast enhancement, bilateral denoising, and normal + inverted Otsu thresholding—supporting standard white/yellow plates, black official plates (`19 TC 001`), blue police plates (`34 A 54811`), and two-line plates (`34 BC 6585`).
3. **Turkish Plate Normalization & Validation (`alpr/plates.py`)**:
   - Merges multi-line OCR boxes in top-to-bottom, left-to-right reading order.
   - Removes `TR` badge artifacts, corrects common OCR digit/letter confusions, and resolves all 81 Turkish province codes.
4. **Video Tracking & Temporal Voting (`alpr/detector.py`)**:
   - Uses ByteTrack (`model.track`) with confidence-weighted temporal voting across frames for stable plate reads on `araç plaka tanıma systemı.mp4` and uploaded videos.
5. **Custom Web Dashboard & Watchlist (`app.py`, `web/index.html`, `alpr/storage.py`)**:
   - Lightweight Starlette + Uvicorn web app with image/video upload, sample image pills, plate crop inspection, SQLite detection logs, CSV export, and `AUTHORIZED` / `BLACKLIST` watchlist alerts.

## Quick Start

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run unit tests
python -m unittest discover -s tests

# Run reproducible benchmark across all 8 images
python benchmark.py

# Run CLI on a single image, folder, or video
python cli.py --input "trafikcar.jpg" --log-db
python cli.py --input "araç plaka tanıma systemı.mp4" --max-frames 180

# Launch custom web UI (http://127.0.0.1:8000)
python app.py
```
