"""OpenCV debug skeleton and telemetry overlay renderer."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..mathematics.coordinate_mapping import ActiveRegion
from ..mathematics.geometry import HAND_CONNECTIONS

# Minimal modern palette (BGR for OpenCV) matching Modern Minimal dark theme
COLOR_ACCENT = (246, 130, 59)   # #3B82F6 electric blue
COLOR_SECONDARY = (182, 161, 161) # #A1A1B6 muted slate
COLOR_GREEN = (94, 197, 34)     # #22C55E active emerald
COLOR_AMBER = (11, 158, 245)    # #F59E0B warning amber
COLOR_RED = (68, 68, 239)       # #EF4444 destructive red
COLOR_WHITE = (245, 244, 244)   # #F4F4F5 primary crisp white
COLOR_DIM = (122, 113, 113)     # #71717A muted gray

# Backward-compatible aliases
COLOR_CYAN = COLOR_ACCENT
COLOR_BLUE = COLOR_SECONDARY


def _blend_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
    thickness: int = -1,
) -> None:
    """Blend a filled or outlined rectangle in-place on its ROI slice (avoids full-frame copy)."""
    h, w = img.shape[:2]
    bx1 = max(0, min(w, int(x1)))
    by1 = max(0, min(h, int(y1)))
    bx2 = max(0, min(w, int(x2)))
    by2 = max(0, min(h, int(y2)))
    if bx2 <= bx1 or by2 <= by1:
        return
    roi = img[by1:by2, bx1:bx2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (bx2 - bx1 - 1, by2 - by1 - 1), color, thickness)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def draw_debug_overlay(
    frame_bgr: np.ndarray,
    hands: Sequence[object],
    state_name: str = "IDLE",
    gesture_label: str = "",
    active_region: ActiveRegion | None = None,
    quality_ok: bool = True,
    quality_warnings: Sequence[str] = (),
    fps: float = 0.0,
    latency_ms: float = 0.0,
    roi_box: tuple[int, int, int, int] | None = None,
    show_metrics: bool = True,
    dominant_hand: str = "Right",
) -> np.ndarray:
    """Draw hand skeletons, active region, state badge, and warnings onto a copy of ``frame_bgr``."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Active mapping region box with sleek corner brackets
    if active_region is not None:
        x1 = int(active_region.x_min * w)
        y1 = int(active_region.y_min * h)
        x2 = int(active_region.x_max * w)
        y2 = int(active_region.y_max * h)
        _blend_rect(out, x1, y1, x2, y2, COLOR_ACCENT, 0.18, thickness=1)
        tick = max(12, min(24, (x2 - x1) // 12))
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(out, (cx, cy), (cx + dx * tick, cy), COLOR_WHITE, 2, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * tick), COLOR_WHITE, 2, cv2.LINE_AA)

    if roi_box is not None:
        rx, ry, rw, rh = roi_box
        cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), COLOR_AMBER, 1, cv2.LINE_AA)

    # Hand skeletons
    for hand in hands:
        lm = getattr(hand, "landmarks", None)
        if lm is None:
            continue
        handedness = getattr(hand, "handedness", "?")
        conf = float(getattr(hand, "confidence", 0.0))
        is_dom = handedness.lower() == dominant_hand.lower()
        bone_color = COLOR_CYAN if is_dom else COLOR_BLUE
        joint_color = COLOR_WHITE if is_dom else (210, 230, 255)

        pts = [(int(lm[i, 0] * w), int(lm[i, 1] * h)) for i in range(len(lm))]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(out, pts[a], pts[b], bone_color, 2, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            radius = 5 if idx in (4, 8, 12) else (4 if idx in (0, 5, 9, 13, 17, 16, 20) else 3)
            color = COLOR_GREEN if idx == 8 else (COLOR_AMBER if idx == 4 else joint_color)
            cv2.circle(out, pt, radius, color, -1, cv2.LINE_AA)
            if idx in (4, 8, 12):
                cv2.circle(out, pt, radius + 3, bone_color, 1, cv2.LINE_AA)

        # Label near wrist
        if pts:
            wx, wy = pts[0]
            hand_tag = handedness[0] if handedness else "?"
            label = f"{hand_tag} {conf:.2f}"
            cv2.putText(
                out,
                label,
                (max(6, wx - 22), min(h - 10, wy + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                bone_color,
                1,
                cv2.LINE_AA,
            )

    if show_metrics:
        # Subtle top telemetry bar
        _blend_rect(out, 0, 0, w, 34, (10, 14, 20), 0.65, thickness=-1)
        state_color = (
            COLOR_RED if state_name in ("TRACKING_LOST", "EMERGENCY_STOP")
            else COLOR_AMBER if state_name == "PAUSED"
            else COLOR_GREEN if state_name in ("DRAGGING", "PINCH_PENDING")
            else COLOR_CYAN
        )
        cv2.circle(out, (16, 17), 5, state_color, -1, cv2.LINE_AA)
        perf_text = f"{fps:4.1f} FPS  {latency_ms:4.1f} ms"
        (tw, _), _ = cv2.getTextSize(perf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        perf_x = max(12, w - tw - 12)
        status_text = state_name if not gesture_label else f"{state_name} | {gesture_label}"
        max_status_w = max(40, perf_x - 36)
        while len(status_text) > 4:
            (sw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            if sw <= max_status_w:
                break
            status_text = status_text[:-4] + "..."
        cv2.putText(
            out,
            status_text,
            (28, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            perf_text,
            (perf_x, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_CYAN,
            1,
            cv2.LINE_AA,
        )

    if not quality_ok or quality_warnings:
        msg = " | ".join(quality_warnings) if quality_warnings else "LOW TRACKING QUALITY"
        warn_text = f"! {msg}"
        while len(warn_text) > 8:
            (ww, _), _ = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            if ww <= max(60, w - 24):
                break
            warn_text = warn_text[:-4] + "..."
        _blend_rect(out, 0, h - 30, w, h, (18, 18, 45), 0.78, thickness=-1)
        cv2.putText(
            out,
            warn_text,
            (12, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_AMBER,
            1,
            cv2.LINE_AA,
        )

    return out
