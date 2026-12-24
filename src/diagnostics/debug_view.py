"""OpenCV debug skeleton and telemetry overlay renderer."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..mathematics.coordinate_mapping import ActiveRegion
from ..mathematics.geometry import HAND_CONNECTIONS

# Cybernetic cyan / electric blue palette (BGR for OpenCV)
COLOR_CYAN = (255, 229, 0)
COLOR_BLUE = (255, 140, 20)
COLOR_GREEN = (120, 255, 100)
COLOR_AMBER = (0, 200, 255)
COLOR_RED = (60, 70, 255)
COLOR_WHITE = (245, 248, 255)
COLOR_DIM = (110, 125, 140)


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
        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_CYAN, 1)
        cv2.addWeighted(overlay, 0.32, out, 0.68, 0, out)
        tick = max(12, min(28, (x2 - x1) // 10))
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(out, (cx, cy), (cx + dx * tick, cy), COLOR_CYAN, 2, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * tick), COLOR_CYAN, 2, cv2.LINE_AA)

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
            label = f"{handedness[0]} {conf:.2f}"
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
        bar = out.copy()
        cv2.rectangle(bar, (0, 0), (w, 34), (10, 14, 20), -1)
        cv2.addWeighted(bar, 0.65, out, 0.35, 0, out)
        state_color = (
            COLOR_RED if state_name in ("TRACKING_LOST", "EMERGENCY_STOP")
            else COLOR_AMBER if state_name == "PAUSED"
            else COLOR_GREEN if state_name in ("DRAGGING", "PINCH_PENDING")
            else COLOR_CYAN
        )
        cv2.circle(out, (16, 17), 5, state_color, -1, cv2.LINE_AA)
        status_text = state_name if not gesture_label else f"{state_name} | {gesture_label}"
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
        perf_text = f"{fps:4.1f} FPS  {latency_ms:4.1f} ms"
        (tw, _), _ = cv2.getTextSize(perf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            out,
            perf_text,
            (max(200, w - tw - 12), 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_CYAN,
            1,
            cv2.LINE_AA,
        )

    if not quality_ok or quality_warnings:
        msg = " | ".join(quality_warnings) if quality_warnings else "LOW TRACKING QUALITY"
        bar = out.copy()
        cv2.rectangle(bar, (0, h - 30), (w, h), (18, 18, 45), -1)
        cv2.addWeighted(bar, 0.78, out, 0.22, 0, out)
        cv2.putText(
            out,
            f"! {msg}",
            (12, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_AMBER,
            1,
            cv2.LINE_AA,
        )

    return out
