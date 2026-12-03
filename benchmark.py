"""Reproducible benchmark across all project images and the sample video."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

from alpr.detector import ALPRPipeline

# Ground-truth plate strings for the 8 workspace images
GROUND_TRUTH: Dict[str, List[str]] = {
    "car.jpg": ["E796 KOY"],
    "car2.jpg": ["2 BE", "NOT 2B"],
    "carr.jpg": ["UGH-IDK"],
    "audi plaka.jpg": ["34 EP 0095"],
    "ozel-plaka.jpg": ["34 BC 6585"],
    "siyah-plaka.jpg": ["19 TC 001"],
    "togg.jpg": ["33 TC 064"],
    "trafikcar.jpg": ["34 A 54811"],
}


def _compact(text: str) -> str:
    return re.sub(r"[\s-]+", "", text.upper())


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def run_benchmark(
    workspace: Path = Path("."),
    vehicle_model: str = "yolov8s.pt",
    run_video: bool = False,
    max_video_frames: int = 180,
) -> Dict:
    out_dir = workspace / "outputs"
    ann_dir = out_dir / "annotated"
    crop_dir = out_dir / "crops"
    ann_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    pipeline = ALPRPipeline(vehicle_model_path=vehicle_model)

    total_gt = 0
    exact_matches = 0
    compact_matches = 0
    localized_hits = 0
    total_chars = 0
    total_edit_dist = 0
    latencies: List[float] = []
    rows = []

    samples_dir = workspace / "samples"
    if not samples_dir.exists():
        samples_dir = workspace

    for filename, expected_list in GROUND_TRUTH.items():
        img_path = samples_dir / filename
        if not img_path.exists():
            continue

        res = pipeline.detect_image(img_path)
        latencies.append(res.elapsed_ms)
        cv2.imwrite(str(ann_dir / f"{img_path.stem}_annotated.jpg"), res.annotated_bgr)

        for idx, det in enumerate(res.detections):
            if det.plate_crop_bgr is not None:
                cv2.imwrite(str(crop_dir / f"{img_path.stem}_plate{idx+1}.jpg"), det.plate_crop_bgr)

        pred_texts = [d.text for d in res.detections]
        used_preds = set()

        for gt in expected_list:
            total_gt += 1
            gt_c = _compact(gt)
            total_chars += len(gt_c)

            best_idx = None
            best_dist = 10**6
            for i, p in enumerate(pred_texts):
                if i in used_preds:
                    continue
                d = _levenshtein(gt_c, _compact(p))
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            if best_idx is not None:
                used_preds.add(best_idx)
                pred = pred_texts[best_idx]
                det_obj = res.detections[best_idx]
                localized_hits += 1
                total_edit_dist += best_dist
                is_exact = pred.upper() == gt.upper()
                is_compact = _compact(pred) == gt_c
                if is_exact:
                    exact_matches += 1
                if is_compact:
                    compact_matches += 1
                rows.append(
                    {
                        "image": filename,
                        "expected": gt,
                        "predicted": pred,
                        "confidence": round(det_obj.confidence, 3),
                        "detector": det_obj.detector_source,
                        "variant": det_obj.best_variant,
                        "province": det_obj.parsed.province_name if det_obj.parsed else None,
                        "exact_match": is_exact,
                        "compact_match": is_compact,
                        "cer": round(best_dist / max(1, len(gt_c)), 3),
                        "latency_ms": round(res.elapsed_ms, 1),
                    }
                )
            else:
                total_edit_dist += len(gt_c)
                rows.append(
                    {
                        "image": filename,
                        "expected": gt,
                        "predicted": None,
                        "confidence": 0.0,
                        "detector": None,
                        "variant": None,
                        "province": None,
                        "exact_match": False,
                        "compact_match": False,
                        "cer": 1.0,
                        "latency_ms": round(res.elapsed_ms, 1),
                    }
                )

    summary = {
        "vehicle_model": vehicle_model,
        "plate_model_loaded": pipeline.plate_model is not None,
        "device": "cuda" if pipeline.use_gpu else "cpu",
        "total_plates": total_gt,
        "plate_localization_rate": round(localized_hits / max(1, total_gt) * 100.0, 2),
        "exact_match_accuracy": round(exact_matches / max(1, total_gt) * 100.0, 2),
        "compact_match_accuracy": round(compact_matches / max(1, total_gt) * 100.0, 2),
        "character_error_rate": round(total_edit_dist / max(1, total_chars) * 100.0, 2),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "results": rows,
    }

    video_file = workspace / "araç plaka tanıma systemı.mp4"
    if run_video and video_file.exists():
        vid_out = out_dir / "annotated_video.mp4"
        summary["video_summary"] = pipeline.process_video(
            video_file,
            output_path=vid_out,
            ocr_interval=3,
            max_frames=max_video_frames,
        )

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# ALPR Benchmark Report",
        "",
        f"- **Vehicle Model:** `{summary['vehicle_model']}`",
        f"- **Dedicated Plate YOLO Loaded:** `{summary['plate_model_loaded']}`",
        f"- **Device:** `{summary['device']}`",
        f"- **Total Ground-Truth Plates:** {summary['total_plates']}",
        f"- **Plate Localization Rate:** {summary['plate_localization_rate']}%",
        f"- **Exact-Match OCR Accuracy:** {summary['exact_match_accuracy']}%",
        f"- **Compact-Match Accuracy (ignoring spaces/hyphens):** {summary['compact_match_accuracy']}%",
        f"- **Character Error Rate (CER):** {summary['character_error_rate']}%",
        f"- **Average Latency:** {summary['avg_latency_ms']} ms/image",
        "",
        "| Image | Expected | Predicted | Conf | Source | Variant | Province | Exact | Compact | Latency (ms) |",
        "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :---: | :---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['image']} | `{r['expected']}` | `{r['predicted']}` | {r['confidence']:.3f} | "
            f"{r['detector'] or '-'} | {r['variant'] or '-'} | {r['province'] or '-'} | "
            f"{'PASS' if r['exact_match'] else 'FAIL'} | {'PASS' if r['compact_match'] else 'FAIL'} | {r['latency_ms']} |"
        )

    if "video_summary" in summary:
        vs = summary["video_summary"]
        md_lines.extend(
            [
                "",
                "## Video Tracking Summary",
                f"- **Frames Processed:** {vs['frames_processed']} ({vs['processing_fps']} FPS, {vs['elapsed_seconds']}s)",
                f"- **Tracked Plates:** `{json.dumps(vs['tracks'], ensure_ascii=False)}`",
                f"- **Untracked Reads:** `{json.dumps(vs['untracked_plates'], ensure_ascii=False)}`",
            ]
        )

    (out_dir / "benchmark_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
