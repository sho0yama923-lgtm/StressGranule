"""Stress granule segmentation and Cellpose mask generation."""

from .cellpose_masks import MaskGenerationResult, generate_cell_masks
from .pipeline import DetectionResult, detect_spots_log

__all__ = [
    "DetectionResult",
    "MaskGenerationResult",
    "detect_spots_hmaxima",
    "detect_spots_log",
    "generate_cell_masks",
]


def __getattr__(name: str):
    if name == "detect_spots_hmaxima":
        from .pipeline_hmaxima import detect_spots_hmaxima

        return detect_spots_hmaxima
    raise AttributeError(name)
