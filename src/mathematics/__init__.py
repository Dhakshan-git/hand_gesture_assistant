"""Mathematical utilities for AETHER."""

from __future__ import annotations

from .coordinate_mapping import (
    ActiveRegion,
    CoordinateMapper,
    CursorSample,
    MonitorInfo,
    PinchAnchorStabilizer,
    get_monitors,
)
from .geometry import (
    LANDMARK_INDICES,
    angle_deg,
    aspect_corrected_distance,
    estimate_hand_orientation,
    finger_curl_angle_deg,
    finger_extension_ratio,
    is_finger_extended,
    palm_center,
)
from .normalization import (
    HandScaleInfo,
    NormalizedHand,
    compute_hand_scale,
    normalize_hand,
)
from .one_euro_filter import OneEuroFilter, OneEuroFilter2D

__all__ = [
    "ActiveRegion",
    "CoordinateMapper",
    "CursorSample",
    "HandScaleInfo",
    "LANDMARK_INDICES",
    "MonitorInfo",
    "NormalizedHand",
    "OneEuroFilter",
    "OneEuroFilter2D",
    "PinchAnchorStabilizer",
    "angle_deg",
    "aspect_corrected_distance",
    "compute_hand_scale",
    "estimate_hand_orientation",
    "finger_curl_angle_deg",
    "finger_extension_ratio",
    "get_monitors",
    "is_finger_extended",
    "normalize_hand",
    "palm_center",
]
