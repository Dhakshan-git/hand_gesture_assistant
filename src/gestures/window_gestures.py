"""Two-handed window grab, move, resize, maximize/restore gesture detector."""

from __future__ import annotations

import math
from typing import Any

from ..mathematics.normalization import NormalizedHand
from .pointer import PointerDetector


class WindowGestureDetector:
    """Detects deliberate two-hand closed-fist grab for moving/resizing windows."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.confirm_s = float(cfg.get("confirm_s", 0.18))
        self.move_gain = float(cfg.get("move_gain", 1.25))
        self.resize_gain = float(cfg.get("resize_gain", 1.15))
        self.maximize_lift_ratio = float(cfg.get("maximize_lift_ratio", 0.12))
        self.restore_drop_ratio = float(cfg.get("restore_drop_ratio", 0.12))

        self._pointer = PointerDetector()
        self._candidate_since: float | None = None
        self._active = False
        self._start_midpoint: tuple[float, float] | None = None
        self._start_span: float | None = None
        self._last_midpoint: tuple[float, float] | None = None
        self._last_span: float | None = None
        self._max_triggered = False

    def update_config(self, config: dict[str, Any]) -> None:
        self.confirm_s = float(config.get("confirm_s", self.confirm_s))
        self.move_gain = float(config.get("move_gain", self.move_gain))
        self.resize_gain = float(config.get("resize_gain", self.resize_gain))
        self.maximize_lift_ratio = float(config.get("maximize_lift_ratio", self.maximize_lift_ratio))
        self.restore_drop_ratio = float(config.get("restore_drop_ratio", self.restore_drop_ratio))

    def reset(self) -> None:
        self._candidate_since = None
        self._active = False
        self._start_midpoint = None
        self._start_span = None
        self._last_midpoint = None
        self._last_span = None
        self._max_triggered = False

    def both_grabbing(self, h1: NormalizedHand, h2: NormalizedHand) -> bool:
        return self._pointer.is_closed_fist(h1) and self._pointer.is_closed_fist(h2)

    @staticmethod
    def _geometry(h1: NormalizedHand, h2: NormalizedHand) -> tuple[tuple[float, float], float]:
        c1 = h1.palm_center_img
        c2 = h2.palm_center_img
        mid = (0.5 * (float(c1[0]) + float(c2[0])), 0.5 * (float(c1[1]) + float(c2[1])))
        i1 = h1.landmarks_2d_iso[9]
        i2 = h2.landmarks_2d_iso[9]
        span = math.hypot(float(i2[0]) - float(i1[0]), float(i2[1]) - float(i1[1]))
        return mid, span

    def check_activation(
        self,
        h1: NormalizedHand,
        h2: NormalizedHand,
        timestamp: float,
    ) -> tuple[bool, bool]:
        """Return ``(is_active, just_started)``."""
        grabbing = self.both_grabbing(h1, h2)
        if not self._active:
            if grabbing:
                if self._candidate_since is None:
                    self._candidate_since = timestamp
                if (timestamp - self._candidate_since) >= self.confirm_s:
                    mid, span = self._geometry(h1, h2)
                    self._active = True
                    self._start_midpoint = mid
                    self._start_span = max(span, 0.05)
                    self._last_midpoint = mid
                    self._last_span = max(span, 0.05)
                    self._max_triggered = False
                    return True, True
            else:
                self._candidate_since = None
            return False, False

        if not grabbing:
            self.reset()
            return False, False
        return True, False

    def compute_transform(self, h1: NormalizedHand, h2: NormalizedHand) -> dict[str, Any]:
        """Return incremental move, resize, and optional maximize/restore intent."""
        mid, span = self._geometry(h1, h2)
        span = max(span, 0.05)
        if self._last_midpoint is None or self._last_span is None or self._start_midpoint is None:
            self._last_midpoint = mid
            self._last_span = span
            self._start_midpoint = mid
            return {"dx_norm": 0.0, "dy_norm": 0.0, "dspan_ratio": 0.0, "command": None}

        dx = (mid[0] - self._last_midpoint[0]) * self.move_gain
        dy = (mid[1] - self._last_midpoint[1]) * self.move_gain
        dspan_ratio = ((span - self._last_span) / max(self._last_span, 0.05)) * self.resize_gain
        self._last_midpoint = mid
        self._last_span = span

        # Detect deliberate quick vertical lift/drop relative to grab origin while span stays steady
        command: str | None = None
        total_span_change = abs(span - (self._start_span or span)) / max(self._start_span or span, 0.05)
        if not self._max_triggered and total_span_change < 0.22:
            total_dy = mid[1] - self._start_midpoint[1]
            if total_dy <= -self.maximize_lift_ratio:
                command = "maximize"
                self._max_triggered = True
            elif total_dy >= self.restore_drop_ratio:
                command = "restore"
                self._max_triggered = True

        return {
            "dx_norm": dx,
            "dy_norm": dy,
            "dspan_ratio": dspan_ratio,
            "command": command,
        }
