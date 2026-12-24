"""Data models for tracked hands and MediaPipe landmark results."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..mathematics.normalization import NormalizedHand


@dataclass(slots=True)
class HandDetection:
    """Single detected hand with persistent track ID and optional normalized view."""

    track_id: int
    handedness: str                     # "Left" or "Right"
    handedness_score: float             # MediaPipe classification probability
    landmarks: np.ndarray               # (21, 3) normalized image coords [0..1]
    world_landmarks: np.ndarray | None  # (21, 3) metric world coords relative to palm center
    timestamp: float
    confidence: float = 0.0             # Composite confidence (0..1)
    temporal_consistency: float = 1.0   # Frame-to-frame stability (0..1)
    visibility: float = 1.0             # Fraction of landmarks cleanly inside frame
    missing_frames: int = 0
    normalized: NormalizedHand | None = None

    def landmark_array(self) -> np.ndarray:
        return self.landmarks


@dataclass(slots=True)
class TrackingResult:
    """Output of a single tracking step across zero, one, or two hands."""

    timestamp: float
    frame_id: int
    width: int
    height: int
    hands: list[HandDetection] = field(default_factory=list)
    inference_ms: float = 0.0
    error: str = ""

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(1, self.height)

    def get_hand(self, handedness: str) -> HandDetection | None:
        target = handedness.lower()
        for h in self.hands:
            if h.handedness.lower() == target:
                return h
        return None
