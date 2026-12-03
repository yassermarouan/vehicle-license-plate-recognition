"""Command-line interface for running the enhanced ALPR pipeline on images or videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from alpr.detector import ALPRPipeline
from alpr.storage import ALPRDatabase

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhanced Vehicle & License Plate Recognition CLI")
    parser.add_argument("--input", required=True, help="Path to an image, folder of images, or video")
    parser.add_argument("--output-dir", default="outputs", help="Directory for annotated outputs")
    parser.add_argument("--vehicle-model", default="yolov8s.pt", help="YOLO vehicle model (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--ocr-interval", type=int, default=3, help="Run OCR every N frames in video mode")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max video frames to process")
    parser.add_argument("--log-db", action="store_true", help="Save detections to SQLite log")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = ALPRPipeline(vehicle_model_path=args.vehicle_model)
    db = ALPRDatabase(out_dir / "alpr_logs.db") if args.log_db else None

    if in_path.is_dir():
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    elif in_path.suffix.lower() in VIDEO_EXTS:
        out_video = out_dir / f"{in_path.stem}_annotated.mp4"
        summary = pipeline.process_video(
            in_path,
            output_path=out_video,
            ocr_interval=args.ocr_interval,
            max_frames=args.max_frames,
        )
        if db is not None:
            for info in summary["tracks"].values():
                db.log_detection(
                    source=in_path.name,
                    plate_text=info["plate"],
                    confidence=info["confidence"],
                    is_turkish=info["is_turkish"],
                    province_name=info["province"],
                )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    else:
        files = [in_path]

    all_results = []
    for img_path in files:
        res = pipeline.detect_image(img_path)
        out_img = out_dir / f"{img_path.stem}_annotated.jpg"
        cv2.imwrite(str(out_img), res.annotated_bgr)
        item = {
            "file": img_path.name,
            "elapsed_ms": round(res.elapsed_ms, 1),
            "vehicles": len(res.vehicle_boxes),
            "plates": [
                {
                    "text": d.text,
                    "confidence": round(d.confidence, 3),
                    "detector": d.detector_source,
                    "variant": d.best_variant,
                    "turkish_province": d.parsed.province_name if d.parsed else None,
                }
                for d in res.detections
            ],
        }
        if db is not None:
            for d in res.detections:
                db.log_detection(
                    source=img_path.name,
                    plate_text=d.text,
                    confidence=d.confidence,
                    vehicle_type=d.vehicle_label,
                    detector_source=d.detector_source,
                    is_turkish=bool(d.parsed and d.parsed.is_turkish),
                    province_name=d.parsed.province_name if d.parsed else None,
                )
        all_results.append(item)

    print(json.dumps(all_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
