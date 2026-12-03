"""Two-stage Vehicle + License Plate Detection, OCR, and Video Tracking pipeline."""

from __future__ import annotations

import logging
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

from alpr.plates import ParsedPlate, merge_ocr_boxes, parse_turkish_plate, score_plate_candidate
from alpr.preprocess import find_plate_candidates_cv, generate_ocr_variants

logger = logging.getLogger(__name__)

# COCO vehicle class IDs: car (2), motorcycle (3), bus (5), truck (7)
VEHICLE_CLASS_IDS = (2, 3, 5, 7)
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"


@dataclass
class PlateDetection:
    text: str
    raw_text: str
    confidence: float
    plate_box: Tuple[int, int, int, int]
    vehicle_box: Optional[Tuple[int, int, int, int]] = None
    vehicle_label: str = "vehicle"
    track_id: Optional[int] = None
    detector_source: str = "yolo_plate"
    best_variant: str = "clahe_gray"
    parsed: Optional[ParsedPlate] = None
    plate_crop_bgr: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class DetectionResult:
    source: str
    image_shape: Tuple[int, int, int]
    detections: List[PlateDetection]
    vehicle_boxes: List[Tuple[int, int, int, int, str, float]]
    annotated_bgr: np.ndarray = field(repr=False)
    elapsed_ms: float = 0.0


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _center_inside(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _expand_box(
    box: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad_x_ratio: float = 0.04,
    pad_y_ratio: float = 0.06,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px = int(w * pad_x_ratio)
    py = int(h * pad_y_ratio)
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(img_w, x2 + px),
        min(img_h, y2 + py),
    )


_CV2_ASCII_MAP = str.maketrans("ÇçĞğİıÖöŞşÜü", "CcGgIiOoSsUu")


def _ascii_label(text: str) -> str:
    """Transliterate Turkish characters to ASCII for OpenCV Hershey fonts."""
    return text.translate(_CV2_ASCII_MAP)


class ALPRPipeline:
    """Two-stage YOLO vehicle + YOLO plate + multi-variant EasyOCR pipeline."""

    def __init__(
        self,
        vehicle_model_path: str = "yolov8s.pt",
        plate_model_path: Optional[str] = None,
        hf_plate_repo: str = "love671/yolov8-license-plate-detection",
        hf_plate_filename: str = "best.pt",
        models_dir: Union[str, Path] = "models",
        languages: Sequence[str] = ("en",),
        gpu: Optional[bool] = None,
        vehicle_conf: float = 0.30,
        plate_conf: float = 0.25,
    ) -> None:
        import torch

        self.use_gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
        self.vehicle_conf = vehicle_conf
        self.plate_conf = plate_conf
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Resolve vehicle model in models_dir if plain filename given
        v_path = Path(vehicle_model_path)
        if not v_path.exists() and not v_path.is_absolute():
            candidate = self.models_dir / vehicle_model_path
            if candidate.exists():
                v_path = candidate
        self.vehicle_model = YOLO(str(v_path))

        self.plate_model: Optional[YOLO] = self._load_plate_model(
            plate_model_path=plate_model_path,
            hf_repo=hf_plate_repo,
            hf_filename=hf_plate_filename,
        )
        self.reader = easyocr.Reader(list(languages), gpu=self.use_gpu, verbose=False)

    def _load_plate_model(
        self,
        plate_model_path: Optional[str],
        hf_repo: str,
        hf_filename: str,
    ) -> Optional[YOLO]:
        if plate_model_path and Path(plate_model_path).exists():
            return YOLO(plate_model_path)

        cached = self.models_dir / "plate_yolov8.pt"
        if cached.exists():
            return YOLO(str(cached))

        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=hf_repo, filename=hf_filename)
            shutil.copy2(downloaded, cached)
            return YOLO(str(cached))
        except Exception as exc:
            logger.warning("Could not load HuggingFace plate model (%s); using OpenCV fallback.", exc)
            return None

    def _read_plate_crop(
        self, plate_bgr: np.ndarray
    ) -> Tuple[str, str, float, str]:
        """Run EasyOCR across multiple preprocessing variants and select via consensus + score."""
        variants = generate_ocr_variants(plate_bgr)
        candidates: List[Tuple[float, str, str, float, str]] = []
        vote_scores: Counter[str] = Counter()

        for vname, img in variants:
            try:
                ocr_res = self.reader.readtext(
                    img,
                    detail=1,
                    allowlist=OCR_ALLOWLIST,
                    paragraph=False,
                )
            except Exception:
                continue

            if not ocr_res:
                continue

            raw_merged, avg_conf = merge_ocr_boxes(ocr_res)
            if not raw_merged:
                continue

            parsed = parse_turkish_plate(raw_merged)
            cand_score = score_plate_candidate(parsed.normalized, avg_conf)
            if cand_score <= 0:
                continue

            vote_scores[parsed.normalized] += cand_score
            candidates.append((cand_score, parsed.normalized, raw_merged, avg_conf, vname))

        if not candidates:
            return "", "", 0.0, ""

        # Pick the normalized text with highest cumulative variant-consensus score
        winning_norm = vote_scores.most_common(1)[0][0]
        winning_runs = [c for c in candidates if c[1] == winning_norm]
        best_score, best_norm, best_raw, best_conf, best_variant = max(
            winning_runs, key=lambda item: item[0]
        )
        return best_norm, best_raw, best_conf, best_variant

    def _detect_plate_boxes(
        self,
        image_bgr: np.ndarray,
        vehicle_boxes: List[Tuple[int, int, int, int, str, float]],
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[Tuple[int, int, int, int]], str, str]]:
        """
        Return deduplicated list of:
        (plate_box, parent_vehicle_box, parent_vehicle_label, detector_source).
        """
        h, w = image_bgr.shape[:2]
        raw_plates: List[Tuple[Tuple[int, int, int, int], float, str]] = []

        if self.plate_model is not None:
            # 1a. Full-image plate detection (catches close-ups where car fills frame)
            full_res = self.plate_model.predict(image_bgr, conf=self.plate_conf, verbose=False)[0]
            for box in full_res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0].item())
                raw_plates.append(((x1, y1, x2, y2), conf, "yolo_plate"))

            # 1b. Per-vehicle crop plate detection (boosts recall on smaller/distant vehicles)
            for vx1, vy1, vx2, vy2, _, _ in vehicle_boxes:
                vcrop = image_bgr[vy1:vy2, vx1:vx2]
                if vcrop.size == 0:
                    continue
                crop_res = self.plate_model.predict(vcrop, conf=self.plate_conf, verbose=False)[0]
                for box in crop_res.boxes:
                    px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0].item())
                    raw_plates.append(
                        ((vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2), conf, "yolo_plate_crop")
                    )

        # Deduplicate overlapping plate boxes (keep higher confidence)
        raw_plates.sort(key=lambda item: item[1], reverse=True)
        deduped: List[Tuple[Tuple[int, int, int, int], str]] = []
        for box, _, src in raw_plates:
            if all(_iou(box, existing) < 0.45 for existing, _ in deduped):
                deduped.append((box, src))

        # Associate plates with parent vehicle boxes
        assigned: List[Tuple[Tuple[int, int, int, int], Optional[Tuple[int, int, int, int]], str, str]] = []
        covered_vehicles = set()

        for pbox, src in deduped:
            parent_box = None
            parent_label = "vehicle"
            for idx, (vx1, vy1, vx2, vy2, vlabel, _) in enumerate(vehicle_boxes):
                vbox = (vx1, vy1, vx2, vy2)
                if _center_inside(pbox, vbox):
                    parent_box = vbox
                    parent_label = vlabel
                    covered_vehicles.add(idx)
                    break
            assigned.append((_expand_box(pbox, w, h), parent_box, parent_label, src))

        # 2. OpenCV morphological fallback for any vehicle with no YOLO plate detected
        for idx, (vx1, vy1, vx2, vy2, vlabel, _) in enumerate(vehicle_boxes):
            if idx in covered_vehicles:
                continue
            vcrop = image_bgr[vy1:vy2, vx1:vx2]
            for cx1, cy1, cx2, cy2 in find_plate_candidates_cv(vcrop, max_candidates=2):
                pbox = _expand_box((vx1 + cx1, vy1 + cy1, vx1 + cx2, vy1 + cy2), w, h)
                assigned.append((pbox, (vx1, vy1, vx2, vy2), vlabel, "opencv_fallback"))

        return assigned

    def annotate_image(
        self,
        image_bgr: np.ndarray,
        vehicle_boxes: Sequence[Tuple[int, int, int, int, str, float]],
        detections: Sequence[PlateDetection],
    ) -> np.ndarray:
        """Draw vehicle boxes, tight plate boxes, and recognized plate labels cleanly."""
        vis = image_bgr.copy()

        # Draw vehicle boxes in subtle blue
        for vx1, vy1, vx2, vy2, vlabel, vconf in vehicle_boxes:
            cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), (220, 140, 40), 2)
            cv2.putText(
                vis,
                f"{vlabel} {vconf:.2f}",
                (vx1, max(18, vy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 140, 40),
                1,
                cv2.LINE_AA,
            )

        # Draw plate boxes + label banner in bright green
        for det in detections:
            px1, py1, px2, py2 = det.plate_box
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 220, 80), 2)
            label = det.text if det.text else "UNKNOWN"
            if det.track_id is not None:
                label = f"#{det.track_id} {label}"
            if det.parsed and det.parsed.province_name:
                label = f"{label} ({_ascii_label(det.parsed.province_name)})"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            ty = max(th + 8, py1 - 6)
            cv2.rectangle(vis, (px1, ty - th - 6), (px1 + tw + 8, ty + 4), (0, 180, 60), -1)
            cv2.putText(
                vis,
                label,
                (px1 + 4, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return vis

    def detect_image(self, image_or_path: Union[str, Path, np.ndarray]) -> DetectionResult:
        """Detect vehicles, localize license plates, and read plate text on an image."""
        t0 = time.perf_counter()

        if isinstance(image_or_path, (str, Path)):
            src_name = str(image_or_path)
            image_bgr = cv2.imread(src_name)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read image: {src_name}")
        else:
            src_name = "ndarray"
            image_bgr = image_or_path.copy()

        # Stage 1: Vehicle detection
        veh_res = self.vehicle_model.predict(
            image_bgr, conf=self.vehicle_conf, classes=list(VEHICLE_CLASS_IDS), verbose=False
        )[0]
        vehicle_boxes: List[Tuple[int, int, int, int, str, float]] = []
        for box in veh_res.boxes:
            vx1, vy1, vx2, vy2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0].item())
            vlabel = veh_res.names[cls_id]
            vconf = float(box.conf[0].item())
            vehicle_boxes.append((vx1, vy1, vx2, vy2, vlabel, vconf))

        # Stage 2: Plate localization
        plate_candidates = self._detect_plate_boxes(image_bgr, vehicle_boxes)

        # Stage 3: OCR on each localized plate crop
        detections: List[PlateDetection] = []
        best_cv_per_vehicle: Dict[Optional[Tuple[int, int, int, int]], PlateDetection] = {}

        for pbox, vbox, vlabel, src in plate_candidates:
            px1, py1, px2, py2 = pbox
            crop = image_bgr[py1:py2, px1:px2]
            if crop.size == 0:
                continue
            norm_text, raw_text, conf, variant = self._read_plate_crop(crop)
            compact_len = len(norm_text.replace(" ", "").replace("-", ""))
            if compact_len < 2 or conf < 0.15:
                continue

            parsed = parse_turkish_plate(norm_text)
            det = PlateDetection(
                text=parsed.normalized,
                raw_text=raw_text,
                confidence=conf,
                plate_box=pbox,
                vehicle_box=vbox,
                vehicle_label=vlabel,
                detector_source=src,
                best_variant=variant,
                parsed=parsed,
                plate_crop_bgr=crop,
            )

            if src == "opencv_fallback":
                prev = best_cv_per_vehicle.get(vbox)
                if prev is None or score_plate_candidate(det.text, det.confidence) > score_plate_candidate(
                    prev.text, prev.confidence
                ):
                    best_cv_per_vehicle[vbox] = det
            else:
                detections.append(det)

        detections.extend(best_cv_per_vehicle.values())
        annotated = self.annotate_image(image_bgr, vehicle_boxes, detections)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return DetectionResult(
            source=src_name,
            image_shape=image_bgr.shape,
            detections=detections,
            vehicle_boxes=vehicle_boxes,
            annotated_bgr=annotated,
            elapsed_ms=elapsed_ms,
        )

    def process_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        ocr_interval: int = 3,
        max_frames: Optional[int] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Process a video with Ultralytics ByteTrack vehicle tracking + temporal OCR voting.
        Returns summary metrics and per-track stabilized plate readings.
        """
        video_path = str(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        writer = None
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        # Temporal voting per track_id
        track_votes: Dict[int, Counter[str]] = defaultdict(Counter)
        track_best_conf: Dict[int, float] = defaultdict(float)
        track_last_plate_box: Dict[int, Tuple[int, int, int, int]] = {}
        untracked_reads: Counter[str] = Counter()

        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if max_frames is not None and frame_idx > max_frames:
                    break

                track_res = self.vehicle_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=self.vehicle_conf,
                    classes=list(VEHICLE_CLASS_IDS),
                    verbose=False,
                )[0]

                vehicle_boxes: List[Tuple[int, int, int, int, str, float]] = []
                frame_track_ids: Dict[Tuple[int, int, int, int], Optional[int]] = {}

                for box in track_res.boxes:
                    vx1, vy1, vx2, vy2 = map(int, box.xyxy[0].tolist())
                    cls_id = int(box.cls[0].item())
                    vlabel = track_res.names[cls_id]
                    vconf = float(box.conf[0].item())
                    tid = int(box.id[0].item()) if box.id is not None else None
                    vbox = (vx1, vy1, vx2, vy2)
                    vehicle_boxes.append((vx1, vy1, vx2, vy2, vlabel, vconf))
                    frame_track_ids[vbox] = tid

                frame_detections: List[PlateDetection] = []
                run_ocr_now = (frame_idx - 1) % max(1, ocr_interval) == 0

                if run_ocr_now:
                    plate_cands = self._detect_plate_boxes(frame, vehicle_boxes)
                    for pbox, vbox, vlabel, src in plate_cands:
                        px1, py1, px2, py2 = pbox
                        crop = frame[py1:py2, px1:px2]
                        if crop.size == 0:
                            continue
                        norm_text, raw_text, conf, variant = self._read_plate_crop(crop)
                        if len(norm_text.replace(" ", "").replace("-", "")) < 3 or conf < 0.25:
                            continue
                        tid = frame_track_ids.get(vbox) if vbox is not None else None
                        parsed = parse_turkish_plate(norm_text)
                        weight = conf * (1.4 if parsed.is_turkish else 1.0)

                        if tid is not None:
                            track_votes[tid][parsed.normalized] += weight
                            track_best_conf[tid] = max(track_best_conf[tid], conf)
                            track_last_plate_box[tid] = pbox
                            voted_text = track_votes[tid].most_common(1)[0][0]
                        else:
                            untracked_reads[parsed.normalized] += weight
                            voted_text = parsed.normalized

                        frame_detections.append(
                            PlateDetection(
                                text=voted_text,
                                raw_text=raw_text,
                                confidence=conf,
                                plate_box=pbox,
                                vehicle_box=vbox,
                                vehicle_label=vlabel,
                                track_id=tid,
                                detector_source=src,
                                best_variant=variant,
                                parsed=parse_turkish_plate(voted_text),
                            )
                        )
                else:
                    # Reuse stabilized voted plate text on intermediate frames
                    for vbox, tid in frame_track_ids.items():
                        if tid is not None and tid in track_votes and tid in track_last_plate_box:
                            voted_text = track_votes[tid].most_common(1)[0][0]
                            frame_detections.append(
                                PlateDetection(
                                    text=voted_text,
                                    raw_text=voted_text,
                                    confidence=track_best_conf[tid],
                                    plate_box=track_last_plate_box[tid],
                                    vehicle_box=vbox,
                                    track_id=tid,
                                    parsed=parse_turkish_plate(voted_text),
                                )
                            )

                if writer is not None:
                    annotated = self.annotate_image(frame, vehicle_boxes, frame_detections)
                    writer.write(annotated)

                if progress_cb is not None:
                    progress_cb(frame_idx, max_frames or total_frames or frame_idx)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed_s = time.perf_counter() - t_start
        stabilized_tracks = {}
        for tid, votes in track_votes.items():
            best_plate, total_weight = votes.most_common(1)[0]
            parsed = parse_turkish_plate(best_plate)
            stabilized_tracks[tid] = {
                "plate": best_plate,
                "confidence": round(track_best_conf[tid], 3),
                "vote_weight": round(total_weight, 3),
                "is_turkish": parsed.is_turkish,
                "province": parsed.province_name,
            }

        return {
            "video": video_path,
            "output_video": str(output_path) if output_path else None,
            "frames_processed": frame_idx,
            "elapsed_seconds": round(elapsed_s, 2),
            "processing_fps": round(frame_idx / max(0.001, elapsed_s), 2),
            "tracks": stabilized_tracks,
            "untracked_plates": dict(untracked_reads.most_common(10)),
        }
