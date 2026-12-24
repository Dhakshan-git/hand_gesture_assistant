"""Synthetic anatomical 21-point hand landmark fixtures for deterministic testing."""

from __future__ import annotations

import math

import numpy as np

from src.mathematics.normalization import normalize_hand
from src.tracking.landmark_model import HandDetection, TrackingResult


def _rot2d(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    r = np.array([[c, -s], [s, c]], dtype=np.float64)
    out = pts.copy()
    out[:, :2] = pts[:, :2] @ r.T
    return out


def make_hand_landmarks(
    pose: str = "open_palm",
    center: tuple[float, float] = (0.5, 0.5),
    scale: float = 0.22,
    handedness: str = "Right",
    roll_deg: float = 0.0,
    aspect_ratio: float = 4.0 / 3.0,
    finger_scale: float = 1.0,
    pinch_gap: float | None = None,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build anatomically plausible (21, 3) normalized image landmarks.

    All coordinates are constructed in isotropic units (scaled by ``scale``),
    rotated by ``roll_deg``, mirrored for left hand, converted into normalized
    image coordinates honoring ``aspect_ratio``, and translated to ``center``.
    """
    lm = np.zeros((21, 3), dtype=np.float64)

    # Palm anchors in hand-local isotropic coords (y negative = upward)
    lm[0] = [0.0, 0.55, 0.0]     # WRIST
    lm[1] = [-0.26, 0.34, -0.02] # THUMB_CMC
    lm[5] = [-0.30, -0.45, 0.0]  # INDEX_MCP
    lm[9] = [-0.02, -0.50, 0.0]  # MIDDLE_MCP
    lm[13] = [0.22, -0.44, 0.0]  # RING_MCP
    lm[17] = [0.42, -0.32, 0.0]  # PINKY_MCP

    fs = float(finger_scale)

    def _straight_finger(mcp_i: int, pip_i: int, dip_i: int, tip_i: int, base_len: float, dx: float = 0.0) -> None:
        base = lm[mcp_i]
        seg = (base_len * fs) / 3.0
        lm[pip_i] = base + [dx * 0.3, -seg, 0.0]
        lm[dip_i] = base + [dx * 0.6, -seg * 2.0, 0.0]
        lm[tip_i] = base + [dx, -seg * 3.0, 0.0]

    def _curled_finger(mcp_i: int, pip_i: int, dip_i: int, tip_i: int, base_len: float) -> None:
        base = lm[mcp_i]
        l1 = base_len * fs * 0.35
        # Curl sharply downward & forward into palm
        lm[pip_i] = base + [0.0, -l1 * 0.3, -0.08]
        lm[dip_i] = base + [0.0, l1 * 0.55, -0.18]
        lm[tip_i] = base + [0.0, l1 * 1.15, -0.14]

    # Default thumb extended outward
    lm[2] = [-0.46, 0.14, -0.03]
    lm[3] = [-0.62, -0.05, -0.04]
    lm[4] = [-0.76, -0.22, -0.05]

    if pose == "open_palm":
        _straight_finger(5, 6, 7, 8, 0.78, dx=-0.06)
        _straight_finger(9, 10, 11, 12, 0.86, dx=-0.01)
        _straight_finger(13, 14, 15, 16, 0.80, dx=0.04)
        _straight_finger(17, 18, 19, 20, 0.62, dx=0.09)
    elif pose == "point":
        _straight_finger(5, 6, 7, 8, 0.78, dx=0.0)
        _curled_finger(9, 10, 11, 12, 0.86)
        _curled_finger(13, 14, 15, 16, 0.80)
        _curled_finger(17, 18, 19, 20, 0.62)
    elif pose == "scroll_two_finger":
        _straight_finger(5, 6, 7, 8, 0.78, dx=-0.04)
        _straight_finger(9, 10, 11, 12, 0.86, dx=0.04)
        _curled_finger(13, 14, 15, 16, 0.80)
        _curled_finger(17, 18, 19, 20, 0.62)
    elif pose == "fist":
        lm[2] = [-0.36, 0.12, -0.05]
        lm[3] = [-0.22, 0.00, -0.14]
        lm[4] = [-0.08, -0.05, -0.18]
        _curled_finger(5, 6, 7, 8, 0.78)
        _curled_finger(9, 10, 11, 12, 0.86)
        _curled_finger(13, 14, 15, 16, 0.80)
        _curled_finger(17, 18, 19, 20, 0.62)
    elif pose == "pinch_index":
        gap = 0.08 if pinch_gap is None else float(pinch_gap)
        _straight_finger(5, 6, 7, 8, 0.76, dx=-0.06)
        lm[7] = [-0.36, -0.82, -0.05]
        lm[8] = [-0.38, -0.66 - gap * 0.5, -0.08]
        lm[2] = [-0.42, 0.10, -0.05]
        lm[3] = [-0.44, -0.25, -0.07]
        lm[4] = [-0.38, -0.66 + gap * 0.5, -0.08]
        _curled_finger(9, 10, 11, 12, 0.86)
        _curled_finger(13, 14, 15, 16, 0.80)
        _curled_finger(17, 18, 19, 20, 0.62)
    elif pose == "pinch_middle":
        gap = 0.08 if pinch_gap is None else float(pinch_gap)
        _straight_finger(5, 6, 7, 8, 0.78, dx=-0.08)
        lm[10] = [-0.08, -0.80, -0.05]
        lm[11] = [-0.14, -0.88, -0.08]
        lm[12] = [-0.18, -0.70 - gap * 0.5, -0.10]
        lm[2] = [-0.32, 0.08, -0.05]
        lm[3] = [-0.26, -0.28, -0.08]
        lm[4] = [-0.18, -0.70 + gap * 0.5, -0.10]
        _curled_finger(13, 14, 15, 16, 0.80)
        _curled_finger(17, 18, 19, 20, 0.62)
    else:
        raise ValueError(f"Unknown synthetic pose: {pose}")

    # Mirror x for left hand
    if handedness.lower() == "left":
        lm[:, 0] = -lm[:, 0]

    # Apply roll rotation
    if abs(roll_deg) > 1e-6:
        lm = _rot2d(lm, roll_deg)

    # Scale to image space and apply aspect ratio correction (isotropic y, divide x by aspect)
    lm *= scale
    lm[:, 0] /= aspect_ratio
    lm[:, 0] += center[0]
    lm[:, 1] += center[1]

    if noise_std > 0.0:
        gen = rng or np.random.default_rng(42)
        lm[:, :2] += gen.normal(0.0, noise_std, size=(21, 2))

    return lm


def make_detection(
    pose: str = "open_palm",
    timestamp: float = 0.0,
    center: tuple[float, float] = (0.5, 0.5),
    scale: float = 0.22,
    handedness: str = "Right",
    roll_deg: float = 0.0,
    aspect_ratio: float = 4.0 / 3.0,
    finger_scale: float = 1.0,
    pinch_gap: float | None = None,
    noise_std: float = 0.0,
    confidence: float = 0.92,
    track_id: int = 1,
    rng: np.random.Generator | None = None,
) -> HandDetection:
    lm = make_hand_landmarks(
        pose=pose,
        center=center,
        scale=scale,
        handedness=handedness,
        roll_deg=roll_deg,
        aspect_ratio=aspect_ratio,
        finger_scale=finger_scale,
        pinch_gap=pinch_gap,
        noise_std=noise_std,
        rng=rng,
    )
    norm = normalize_hand(
        lm,
        handedness=handedness,
        aspect_ratio=aspect_ratio,
        scale_mode="hybrid",
        world_landmarks=None,
    )
    return HandDetection(
        track_id=track_id,
        handedness=handedness,
        handedness_score=confidence,
        landmarks=lm,
        world_landmarks=None,
        timestamp=timestamp,
        confidence=confidence,
        temporal_consistency=0.95,
        visibility=1.0,
        normalized=norm,
    )


def make_result(
    hands: list[HandDetection],
    timestamp: float,
    frame_id: int = 1,
    width: int = 640,
    height: int = 480,
) -> TrackingResult:
    return TrackingResult(
        timestamp=timestamp,
        frame_id=frame_id,
        width=width,
        height=height,
        hands=hands,
    )
