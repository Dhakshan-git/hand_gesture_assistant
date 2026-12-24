"""Scale-, rotation-, and position-invariant hand landmark normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import (
    FINGER_JOINTS,
    estimate_hand_orientation,
    finger_curl_angle_deg,
    finger_extension_ratio,
    finger_length,
    is_finger_extended,
    palm_center,
    to_aspect_corrected,
)


@dataclass(slots=True)
class HandScaleInfo:
    """Candidate hand size references and their stability diagnostics."""

    palm_width: float          # dist(INDEX_MCP, PINKY_MCP)
    palm_length: float         # dist(WRIST, MIDDLE_MCP)
    palm_span: float           # dist(WRIST, INDEX_MCP) / PINKY_MCP avg
    reference_scale: float     # chosen composite scale reference
    mode: str                  # "palm_width", "palm_length", or "hybrid"
    world_scale: float = 0.0   # 3D world palm length in meters (when available)


@dataclass(slots=True)
class NormalizedHand:
    """Scale-invariant geometric description of one hand frame."""

    handedness: str
    aspect_ratio: float
    landmarks_2d_iso: np.ndarray        # (21, 3) aspect-corrected image landmarks
    landmarks_palm_rel: np.ndarray      # (21, 3) centered at palm, divided by scale
    world_landmarks: np.ndarray | None  # (21, 3) optional MediaPipe world landmarks (meters)
    scale: HandScaleInfo
    palm_center_img: np.ndarray         # (3,) normalized image coordinates (for cursor/anchor)
    orientation: dict[str, float]
    finger_lengths: dict[str, float]
    finger_curl_deg: dict[str, float]
    finger_ext_ratio: dict[str, float]
    fingers_extended: dict[str, bool]
    pinch_distances_norm: dict[str, float] = field(default_factory=dict)

    def tip_distance_norm(self, idx_a: int, idx_b: int, use_3d_world: bool = False) -> float:
        """Distance between two landmarks divided by stable hand scale reference."""
        if use_3d_world and self.world_landmarks is not None and self.scale.world_scale > 1e-6:
            d = float(np.linalg.norm(self.world_landmarks[idx_a] - self.world_landmarks[idx_b]))
            return d / self.scale.world_scale
        return float(np.linalg.norm(self.landmarks_palm_rel[idx_a] - self.landmarks_palm_rel[idx_b]))

    def thumb_index_ratio(self) -> float:
        """Normalized thumb-tip to index-tip distance (scale-invariant pinch metric)."""
        return self.pinch_distances_norm["thumb_index"]

    def thumb_middle_ratio(self) -> float:
        """Normalized thumb-tip to middle-tip distance."""
        return self.pinch_distances_norm["thumb_middle"]

    def extended_count(self, include_thumb: bool = False) -> int:
        names = ("thumb", "index", "middle", "ring", "pinky") if include_thumb else (
            "index", "middle", "ring", "pinky"
        )
        return sum(1 for name in names if self.fingers_extended.get(name, False))


def compute_hand_scale(
    landmarks_iso: np.ndarray,
    mode: str = "hybrid",
    world_landmarks: np.ndarray | None = None,
) -> HandScaleInfo:
    """Compute a stable hand-size reference from aspect-corrected landmarks.

    Evaluates:
      - ``palm_width``: distance between INDEX_MCP (5) and PINKY_MCP (17).
        Stable under forward/backward tilt; shrinks under yaw (side-view rotation).
      - ``palm_length``: distance between WRIST (0) and MIDDLE_MCP (9).
        Stable under yaw; shrinks under pitch tilt.
      - ``hybrid``: robust blend ``max(palm_length, 1.12 * palm_width, 0.55*(len + 1.12*width))``
        weighted smoothly so neither yaw nor pitch rotation collapses the denominator!
    """
    pts2 = landmarks_iso[:, :2]
    palm_width = float(np.linalg.norm(pts2[5] - pts2[17]))
    palm_length = float(np.linalg.norm(pts2[0] - pts2[9]))
    span_idx = float(np.linalg.norm(pts2[0] - pts2[5]))
    span_pnk = float(np.linalg.norm(pts2[0] - pts2[17]))
    palm_span = 0.5 * (span_idx + span_pnk)

    # Anatomically, palm_length ≈ 1.15–1.30 × palm_width for most adult hands.
    # Taking a soft blend biased toward the larger foreshortening-resistant projection
    # prevents pinch ratios from exploding when the hand rotates sideways or tilts.
    scaled_width = 1.18 * palm_width
    if mode == "palm_width":
        ref = palm_width
    elif mode == "palm_length":
        ref = palm_length
    else:
        geo_blend = math.sqrt(max(palm_length * scaled_width, 1e-12))
        robust_max = max(palm_length, scaled_width, palm_span * 0.96)
        ref = 0.45 * geo_blend + 0.55 * robust_max
        mode = "hybrid"

    ref = max(ref, 1e-4)

    world_scale = 0.0
    if world_landmarks is not None and world_landmarks.shape == (21, 3):
        w_len = float(np.linalg.norm(world_landmarks[0] - world_landmarks[9]))
        w_wid = float(np.linalg.norm(world_landmarks[5] - world_landmarks[17]))
        world_scale = max(0.5 * (w_len + 1.18 * w_wid), 1e-4)

    return HandScaleInfo(
        palm_width=palm_width,
        palm_length=palm_length,
        palm_span=palm_span,
        reference_scale=ref,
        mode=mode,
        world_scale=world_scale,
    )


def normalize_hand(
    landmarks: np.ndarray,
    handedness: str = "Right",
    aspect_ratio: float = 4.0 / 3.0,
    scale_mode: str = "hybrid",
    world_landmarks: np.ndarray | None = None,
    use_world_for_pinch: bool = True,
) -> NormalizedHand:
    """Convert raw 21x3 normalized image landmarks into a ``NormalizedHand``.

    Corrects for image aspect ratio before computing Euclidean distances so horizontal
    and vertical hand movement produce identical metrics on 16:9 / 4:3 webcams.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {lm.shape}")

    wlm: np.ndarray | None = None
    if world_landmarks is not None:
        arr = np.asarray(world_landmarks, dtype=np.float64)
        if arr.shape == (21, 3):
            wlm = arr

    lm_iso = to_aspect_corrected(lm, aspect_ratio=aspect_ratio)
    # Keep z scaled consistently in aspect-corrected space
    scale = compute_hand_scale(lm_iso, mode=scale_mode, world_landmarks=wlm)
    p_center_iso = palm_center(lm_iso)
    p_center_img = palm_center(lm)

    lm_rel = (lm_iso - p_center_iso) / scale.reference_scale
    orientation = estimate_hand_orientation(wlm if wlm is not None else lm_iso, handedness=handedness)

    f_lengths: dict[str, float] = {}
    f_curls: dict[str, float] = {}
    f_ratios: dict[str, float] = {}
    f_ext: dict[str, bool] = {}

    angle_source = wlm if wlm is not None else lm_iso
    for name in FINGER_JOINTS:
        f_lengths[name] = finger_length(lm, name, aspect_ratio=aspect_ratio) / scale.reference_scale
        f_curls[name] = finger_curl_angle_deg(angle_source, name, use_3d=True)
        # Straightness ratio is most reliable in 2D isotropic coordinates without monocular z noise
        f_ratios[name] = finger_extension_ratio(lm, name, aspect_ratio=aspect_ratio)
        f_ext[name] = is_finger_extended(
            lm,
            name,
            aspect_ratio=aspect_ratio,
            use_3d=(wlm is not None),
        )
        # Use 3D curl angle from world landmarks when available for robustness under rotation
        if wlm is not None:
            min_ang = 136.0 if name == "thumb" else 146.0
            min_rat = 0.72 if name == "thumb" else 0.76
            f_ext[name] = (f_curls[name] >= min_ang) and (f_ratios[name] >= min_rat)

    # Pinch distance ratios combine 2D isotropic distance with optional 3D world metric.
    # For pinch, pure 2D isotropic can look falsely pinched when one finger overlaps in Z;
    # blending in world 3D reduces false positives without suffering full monocular Z jitter.
    def _pinch_metric(a: int, b: int) -> float:
        d2d = float(np.linalg.norm(lm_rel[a, :2] - lm_rel[b, :2]))
        if use_world_for_pinch and wlm is not None and scale.world_scale > 1e-6:
            d3d = float(np.linalg.norm(wlm[a] - wlm[b])) / scale.world_scale
            return 0.60 * d2d + 0.40 * d3d
        return d2d

    pinch_distances = {
        "thumb_index": _pinch_metric(4, 8),
        "thumb_middle": _pinch_metric(4, 12),
        "thumb_ring": _pinch_metric(4, 16),
        "thumb_pinky": _pinch_metric(4, 20),
        "index_middle": float(np.linalg.norm(lm_rel[8, :2] - lm_rel[12, :2])),
        "thumb_index_pip": _pinch_metric(4, 6),
        "thumb_middle_pip": _pinch_metric(4, 10),
    }

    return NormalizedHand(
        handedness=handedness,
        aspect_ratio=aspect_ratio,
        landmarks_2d_iso=lm_iso,
        landmarks_palm_rel=lm_rel,
        world_landmarks=wlm,
        scale=scale,
        palm_center_img=p_center_img,
        orientation=orientation,
        finger_lengths=f_lengths,
        finger_curl_deg=f_curls,
        finger_ext_ratio=f_ratios,
        fingers_extended=f_ext,
        pinch_distances_norm=pinch_distances,
    )
