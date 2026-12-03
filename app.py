"""Custom Starlette + Uvicorn web application for the Enhanced ALPR System (no Streamlit)."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from alpr.detector import ALPRPipeline
from alpr.storage import ALPRDatabase

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

_PIPELINES: Dict[str, ALPRPipeline] = {}


def get_pipeline(vehicle_model: str = "yolov8s.pt") -> ALPRPipeline:
    if vehicle_model not in {"yolov8n.pt", "yolov8s.pt", "yolov8x.pt"}:
        vehicle_model = "yolov8s.pt"
    if vehicle_model not in _PIPELINES:
        _PIPELINES[vehicle_model] = ALPRPipeline(vehicle_model_path=vehicle_model)
    return _PIPELINES[vehicle_model]


def get_db() -> ALPRDatabase:
    return ALPRDatabase(OUTPUTS_DIR / "alpr_logs.db")


def _encode_bgr_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


async def index(_: Request) -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def api_samples(_: Request) -> JSONResponse:
    images = sorted(
        p.name for p in BASE_DIR.glob("*.jpg") if not p.name.endswith("_annotated.jpg")
    )
    sample_video = (BASE_DIR / "araç plaka tanıma systemı.mp4").exists()
    return JSONResponse({"images": images, "has_sample_video": sample_video})


async def api_sample_file(request: Request) -> Response:
    name = Path(request.path_params["name"]).name
    target = BASE_DIR / name
    if not target.exists() or target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        return JSONResponse({"error": "Sample not found"}, status_code=404)
    return FileResponse(target)


async def api_detect_image(request: Request) -> JSONResponse:
    form = await request.form()
    vehicle_model = str(form.get("vehicle_model") or "yolov8s.pt")
    auto_log = str(form.get("auto_log") or "true").lower() == "true"
    sample_name = form.get("sample_name")
    upload = form.get("file")

    img_bgr: Optional[np.ndarray] = None
    source_name = ""

    if upload is not None and hasattr(upload, "read"):
        raw = await upload.read()
        if raw:
            arr = np.frombuffer(raw, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            source_name = getattr(upload, "filename", None) or "uploaded.jpg"
    elif sample_name:
        safe_name = Path(str(sample_name)).name
        sample_path = BASE_DIR / safe_name
        if sample_path.exists():
            img_bgr = cv2.imread(str(sample_path))
            source_name = safe_name

    if img_bgr is None:
        return JSONResponse({"error": "Please upload an image or choose a valid sample."}, status_code=400)

    pipeline = get_pipeline(vehicle_model)
    result = pipeline.detect_image(img_bgr)
    db = get_db()

    plates_payload = []
    for det in result.detections:
        is_tr = bool(det.parsed and det.parsed.is_turkish)
        province = det.parsed.province_name if det.parsed else None
        if auto_log:
            status = db.log_detection(
                source=source_name,
                plate_text=det.text,
                confidence=det.confidence,
                vehicle_type=det.vehicle_label,
                detector_source=det.detector_source,
                is_turkish=is_tr,
                province_name=province,
            )
        else:
            status = db.check_plate_status(det.text)

        plates_payload.append(
            {
                "text": det.text,
                "raw_text": det.raw_text,
                "confidence": round(det.confidence, 4),
                "vehicle_label": det.vehicle_label,
                "detector_source": det.detector_source,
                "best_variant": det.best_variant,
                "is_turkish": is_tr,
                "province": province,
                "status": status,
                "crop_data_url": _encode_bgr_data_url(det.plate_crop_bgr) if det.plate_crop_bgr is not None else "",
            }
        )

    return JSONResponse(
        {
            "source": source_name,
            "elapsed_ms": round(result.elapsed_ms, 1),
            "vehicles_detected": len(result.vehicle_boxes),
            "original_data_url": _encode_bgr_data_url(img_bgr),
            "annotated_data_url": _encode_bgr_data_url(result.annotated_bgr),
            "plates": plates_payload,
        }
    )


async def api_detect_video(request: Request) -> JSONResponse:
    form = await request.form()
    vehicle_model = str(form.get("vehicle_model") or "yolov8s.pt")
    ocr_interval = max(1, min(15, int(form.get("ocr_interval") or 3)))
    max_frames_raw = int(form.get("max_frames") or 120)
    max_frames = None if max_frames_raw <= 0 else max_frames_raw
    use_sample = str(form.get("use_sample") or "false").lower() == "true"
    upload = form.get("file")

    target_path: Optional[Path] = None
    temp_file: Optional[Path] = None

    if upload is not None and hasattr(upload, "read"):
        raw = await upload.read()
        if raw:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp.write(raw)
            tmp.close()
            temp_file = Path(tmp.name)
            target_path = temp_file
    elif use_sample:
        candidate = BASE_DIR / "araç plaka tanıma systemı.mp4"
        if candidate.exists():
            target_path = candidate

    if target_path is None:
        return JSONResponse({"error": "Please upload a video or select the sample video."}, status_code=400)

    out_video = OUTPUTS_DIR / "web_video_out.mp4"
    pipeline = get_pipeline(vehicle_model)
    try:
        summary = pipeline.process_video(
            target_path,
            output_path=out_video,
            ocr_interval=ocr_interval,
            max_frames=max_frames,
        )
    finally:
        if temp_file and temp_file.exists():
            temp_file.unlink(missing_ok=True)

    summary["output_url"] = "/outputs/web_video_out.mp4"
    return JSONResponse(summary)


async def api_get_logs(_: Request) -> JSONResponse:
    df = get_db().recent_logs(200)
    return JSONResponse({"logs": df.to_dict(orient="records")})


async def api_clear_logs(_: Request) -> JSONResponse:
    get_db().clear_logs()
    return JSONResponse({"ok": True})


async def api_logs_csv(_: Request) -> Response:
    csv_text = get_db().recent_logs(1000).to_csv(index=False)
    return Response(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="alpr_logs.csv"'},
    )


async def api_get_watchlist(_: Request) -> JSONResponse:
    df = get_db().get_watchlist()
    return JSONResponse({"watchlist": df.to_dict(orient="records")})


async def api_upsert_watchlist(request: Request) -> JSONResponse:
    body: Dict[str, Any] = await request.json()
    plate = str(body.get("plate_text") or "").strip()
    if not plate:
        return JSONResponse({"error": "plate_text is required"}, status_code=400)
    category = str(body.get("category") or "AUTHORIZED").upper()
    note = str(body.get("note") or "")
    get_db().upsert_watchlist(plate, category, note)
    return JSONResponse({"ok": True})


async def api_delete_watchlist(request: Request) -> JSONResponse:
    plate = request.path_params["plate"]
    get_db().remove_watchlist(plate)
    return JSONResponse({"ok": True})


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/samples", api_samples, methods=["GET"]),
        Route("/api/sample-file/{name}", api_sample_file, methods=["GET"]),
        Route("/api/detect/image", api_detect_image, methods=["POST"]),
        Route("/api/detect/video", api_detect_video, methods=["POST"]),
        Route("/api/logs", api_get_logs, methods=["GET"]),
        Route("/api/logs", api_clear_logs, methods=["DELETE"]),
        Route("/api/logs/csv", api_logs_csv, methods=["GET"]),
        Route("/api/watchlist", api_get_watchlist, methods=["GET"]),
        Route("/api/watchlist", api_upsert_watchlist, methods=["POST"]),
        Route("/api/watchlist/{plate}", api_delete_watchlist, methods=["DELETE"]),
        Mount("/outputs", app=StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs"),
    ]
)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
