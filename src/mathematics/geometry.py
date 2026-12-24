"""Geometric calculations for 21-point MediaPipe hand landmarks."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# MediaPipe Hands 21-landmark index definitions
LANDMARK_INDICES = {
    "WRIST": 0,
    "THUMB_CMC": 1,
    "THUMB_MCP": 2,
    "THUMB_IP": 3,
    "THUMB_TIP": 4,
    "INDEX_MCP": 5,
    "INDEX_PIP": 6,
    "INDEX_DIP": 7,
    "INDEX_TIP": 8,
    "MIDDLE_MCP": 9,
    "MIDDLE_PIP": 10,
    "MIDDLE_DIP": 11,
    "MIDDLE_TIP": 12,
    "RING_MCP": 13,
    "RING_PIP": 14,
    "RING_DIP": 15,
    "RING_TIP": 16,
    "PINKY_MCP": 17,
    "PINKY_PIP": 18,
    "PINKY_DIP": 19,
    "PINKY_TIP": 20,
}

FINGER_JOINTS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

PALM_INDICES = (0, 5, 9, 13, 17)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm knuckles
)


def to_aspect_corrected(points: np.ndarray, aspect_ratio: float = 1.0) -> np.ndarray:
    """Scale x and z coordinates by image aspect ratio (width/height) for isotropic distances.

    Preserves y scale. MediaPipe normalized z is scaled roughly like x (image width).
    Expects shape (..., 2) or (..., 3).
    """
    pts = np.asarray(points, dtype=np.float64).copy()
    if aspect_ratio > 0 and aspect_ratio != 1.0:
        pts[..., 0] *= aspect_ratio
        if pts.shape[-1] >= 3:
            pts[..., 2] *= aspect_ratio
    return pts


def aspect_corrected_distance(
    p1: Sequence[float] | np.ndarray,
    p2: Sequence[float] | np.ndarray,
    aspect_ratio: float = 1.0,
    use_z: bool = False,
) -> float:
    """Compute Euclidean distance between two normalized landmarks correcting for aspect ratio."""
    dx = (float(p1[0]) - float(p2[0])) * aspect_ratio
    dy = float(p1[1]) - float(p2[1])
    if use_z and len(p1) >= 3 and len(p2) >= 3:
        # MediaPipe normalized z is scaled roughly like x (image width).
        dz = (float(p1[2]) - float(p2[2])) * aspect_ratio
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return math.hypot(dx, dy)


def angle_deg(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    c: Sequence[float] | np.ndarray,
    use_3d: bool = True,
) -> float:
    """Compute interior angle ABC in degrees (0..180)."""
    va = np.asarray(a[:3] if use_3d else a[:2], dtype=np.float64) - np.asarray(
        b[:3] if use_3d else b[:2], dtype=np.float64
    )
    vc = np.asarray(c[:3] if use_3d else c[:2], dtype=np.float64) - np.asarray(
        b[:3] if use_3d else b[:2], dtype=np.float64
    )
    na = float(np.linalg.norm(va))
    nc = float(np.linalg.norm(vc))
    if na < 1e-8 or nc < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(va, vc) / (na * nc), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def palm_center(landmarks: np.ndarray) -> np.ndarray:
    """Return centroid of the palm anchors (wrist + MCP knuckles)."""
    return np.mean(landmarks[list(PALM_INDICES)], axis=0)


def finger_curl_angle_deg(landmarks: np.ndarray, finger: str, use_3d: bool = True) -> float:
    """Return the bend angle at the main finger joint (PIP for fingers, IP for thumb).

    ~180° means completely straight; smaller angles mean curled.
    """
    j0, j1, j2, j3 = FINGER_JOINTS[finger]
    if finger == "thumb":
        return 0.5 * (
            angle_deg(landmarks[j0], landmarks[j1], landmarks[j2], use_3d=use_3d)
            + angle_deg(landmarks[j1], landmarks[j2], landmarks[j3], use_3d=use_3d)
        )
    pip = angle_deg(landmarks[j0], landmarks[j1], landmarks[j2], use_3d=use_3d)
    dip = angle_deg(landmarks[j1], landmarks[j2], landmarks[j3], use_3d=use_3d)
    return 0.65 * pip + 0.35 * dip


def finger_extension_ratio(
    landmarks: np.ndarray,
    finger: str,
    aspect_ratio: float = 1.0,
    use_z: bool = False,
) -> float:
    """Compute straightness ratio: dist(MCP, TIP) / sum(bone lengths).

    Completely scale-invariant and finger-length-invariant: ~1.0 when straight, <0.65 when curled.
    Defaults to 2D isotropic coordinates to avoid monocular depth noise.
    """
    j0, j1, j2, j3 = FINGER_JOINTS[finger]
    pts = to_aspect_corrected(landmarks, aspect_ratio)
    if not use_z:
        pts = pts[:, :2]
    bone_len = (
        float(np.linalg.norm(pts[j1] - pts[j0]))
        + float(np.linalg.norm(pts[j2] - pts[j1]))
        + float(np.linalg.norm(pts[j3] - pts[j2]))
    )
    if bone_len < 1e-8:
        return 0.0
    direct = float(np.linalg.norm(pts[j3] - pts[j0]))
    return direct / bone_len


def finger_length(landmarks: np.ndarray, finger: str, aspect_ratio: float = 1.0) -> float:
    """Return cumulative anatomical bone length of a finger in aspect-corrected units."""
    j0, j1, j2, j3 = FINGER_JOINTS[finger]
    pts = to_aspect_corrected(landmarks, aspect_ratio)
    return (
        float(np.linalg.norm(pts[j1] - pts[j0]))
        + float(np.linalg.norm(pts[j2] - pts[j1]))
        + float(np.linalg.norm(pts[j3] - pts[j2]))
    )


def is_finger_extended(
    landmarks: np.ndarray,
    finger: str,
    aspect_ratio: float = 1.0,
    min_angle_deg: float = 148.0,
    min_ratio: float = 0.78,
    use_3d: bool = True,
) -> bool:
    """Determine if a finger is extended using both joint angle and straightness ratio.

    Combining angle + ratio works across hand sizes, rotations, and distances from the camera.
    """
    if finger == "thumb":
        min_angle_deg = min(min_angle_deg, 138.0)
        min_ratio = min(min_ratio, 0.74)
    curl = finger_curl_angle_deg(landmarks, finger, use_3d=use_3d)
    ratio = finger_extension_ratio(landmarks, finger, aspect_ratio=aspect_ratio)
    return curl >= min_angle_deg and ratio >= min_ratio


def estimate_hand_orientation(landmarks: np.ndarray, handedness: str = "Right") -> dict[str, float]:
    """Estimate in-plane roll angle and palm normal facing camera.

    Returns dict with:
      - ``roll_deg``: angle of wrist->middle_mcp vector in image plane (0 = upright)
      - ``palm_facing``: sign/magnitude of palm normal z-component (+1 facing camera)
      - ``normal_x``, ``normal_y``, ``normal_z``: unit palm normal
      - ``tilt_factor``: cos(tilt) in [0.25, 1.0], used to compensate scale foreshortening
    """
    wrist = np.asarray(landmarks[0], dtype=np.float64)
    index_mcp = np.asarray(landmarks[5], dtype=np.float64)
    middle_mcp = np.asarray(landmarks[9], dtype=np.float64)
    pinky_mcp = np.asarray(landmarks[17], dtype=np.float64)

    up = middle_mcp - wrist
    roll_deg = math.degrees(math.atan2(float(up[0]), -float(up[1])))

    v1 = index_mcp - wrist
    v2 = pinky_mcp - wrist
    normal = np.cross(v1, v2)
    norm_len = float(np.linalg.norm(normal))
    if norm_len < 1e-8:
        return {
            "roll_deg": roll_deg,
            "palm_facing": 0.0,
            "normal_x": 0.0,
            "normal_y": 0.0,
            "normal_z": 1.0,
            "tilt_factor": 1.0,
        }
    normal /= norm_len
    # Mirror handedness convention so palm facing camera is positive (+1) for both hands.
    if handedness.lower() == "left":
        normal = -normal
    tilt_factor = max(0.25, abs(float(normal[2])))
    return {
        "roll_deg": roll_deg,
        "palm_facing": float(normal[2]),
        "normal_x": float(normal[0]),
        "normal_y": float(normal[1]),
        "normal_z": float(normal[2]),
        "tilt_factor": tilt_factor,
    }
