"""Enhanced Vehicle & License Plate Recognition (ALPR) package."""

from alpr.plates import TURKISH_PROVINCES, normalize_plate_text, parse_turkish_plate

__all__ = [
    "ALPRPipeline",
    "DetectionResult",
    "PlateDetection",
    "TURKISH_PROVINCES",
    "normalize_plate_text",
    "parse_turkish_plate",
]


def __getattr__(name: str):
    if name in {"ALPRPipeline", "DetectionResult", "PlateDetection"}:
        from alpr import detector

        return getattr(detector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
