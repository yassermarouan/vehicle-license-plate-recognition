"""Image preprocessing and OpenCV fallback plate localization utilities."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def generate_ocr_variants(plate_bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """
    Produce complementary preprocessed variants for a localized plate crop.
    Handles normal dark-on-light plates, inverted white-on-black/blue plates,
    low contrast, and small plate resolutions.
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return []

    h, w = plate_bgr.shape[:2]
    if h < 100:
        scale = max(2.0, 120.0 / max(1, h))
        plate_bgr = cv2.resize(
            plate_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

    # Contrast-limited adaptive histogram equalization for shadows & glare
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.bilateralFilter(clahe, d=7, sigmaColor=50, sigmaSpace=50)

    # Otsu normal & inverted binary to handle both white and black/blue backgrounds
    _, otsu_bin = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_inv = cv2.bitwise_not(otsu_bin)

    return [
        ("clahe_gray", clahe),
        ("raw_rgb", cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)),
        ("otsu_bin", otsu_bin),
        ("otsu_inv", otsu_inv),
    ]


def find_plate_candidates_cv(
    vehicle_bgr: np.ndarray,
    max_candidates: int = 3,
) -> List[Tuple[int, int, int, int]]:
    """
    OpenCV morphological + contour heuristic fallback for locating rectangular plate
    regions inside a vehicle bounding box when the neural plate detector misses.
    Returns coordinates (x1, y1, x2, y2) relative to vehicle_bgr.
    """
    if vehicle_bgr is None or vehicle_bgr.size == 0:
        return []

    vh, vw = vehicle_bgr.shape[:2]
    if vh < 30 or vw < 60:
        return []

    gray = cv2.cvtColor(vehicle_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(blur, 50, 180)

    # Close horizontal gaps between plate characters
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, vw // 25), max(3, vh // 60)))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, rect_kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    scored: List[Tuple[float, Tuple[int, int, int, int]]] = []
    vehicle_area = float(vh * vw)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h <= 0 or w <= 0:
            continue
        aspect = w / float(h)
        area_ratio = (w * h) / vehicle_area

        # Standard single-line plates ~2.0..5.5 aspect ratio; two-line plates ~1.2..2.2
        if not (1.2 <= aspect <= 6.0):
            continue
        if not (0.004 <= area_ratio <= 0.25):
            continue
        # Plates rarely sit in the top 25% (roof/windshield) of a vehicle crop
        if y < vh * 0.22:
            continue

        roi_edges = edges[y : y + h, x : x + w]
        edge_density = float(np.count_nonzero(roi_edges)) / float(w * h)
        if edge_density < 0.04:
            continue

        # Prefer lower-middle horizontal positions and plate-like aspect ratios
        center_x = (x + w / 2.0) / vw
        center_bias = 1.0 - abs(center_x - 0.5)
        score = edge_density * 2.0 + center_bias * 0.5
        pad_x = max(4, int(w * 0.04))
        pad_y = max(3, int(h * 0.06))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(vw, x + w + pad_x)
        y2 = min(vh, y + h + pad_y)
        scored.append((score, (x1, y1, x2, y2)))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored[:max_candidates]]
