"""Two-finger vertical and horizontal scroll gesture detector."""

from __future__ import annotations

from typing import Any

from ..mathematics.normalization import NormalizedHand


class ScrollDetector:
    """Detects index+middle extended posture and emits smooth scroll deltas."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.confirm_s = float(cfg.get("confirm_s", 0.10))
        self.exit_confirm_s = float(cfg.get("exit_confirm_s", 0.10))
        self.vertical_sensitivity = float(cfg.get("vertical_sensitivity", 18.0))
        self.horizontal_sensitivity = float(cfg.get("horizontal_sensitivity", 16.0))
        self.dead_zone = float(cfg.get("dead_zone", 0.008))
        self.natural_direction = bool(cfg.get("natural_direction", False))
        self.axis_lock_ratio = float(cfg.get("axis_lock_ratio", 1.45))
        self.smooth_alpha = float(cfg.get("smooth_alpha", 0.35))
        self.inertia_decay = float(cfg.get("inertia_decay", 0.86))

        self._candidate_since: float | None = None
        self._exit_since: float | None = None
        self._active = False
        self._anchor: tuple[float, float] | None = None
        self._smooth_delta: tuple[float, float] = (0.0, 0.0)
        self._velocity: tuple[float, float] = (0.0, 0.0)
        self._accum_v = 0.0
        self._accum_h = 0.0

    def update_config(self, config: dict[str, Any]) -> None:
        self.confirm_s = float(config.get("confirm_s", self.confirm_s))
        self.exit_confirm_s = float(config.get("exit_confirm_s", self.exit_confirm_s))
        self.vertical_sensitivity = float(config.get("vertical_sensitivity", self.vertical_sensitivity))
        self.horizontal_sensitivity = float(config.get("horizontal_sensitivity", self.horizontal_sensitivity))
        self.dead_zone = float(config.get("dead_zone", self.dead_zone))
        self.natural_direction = bool(config.get("natural_direction", self.natural_direction))
        self.axis_lock_ratio = float(config.get("axis_lock_ratio", self.axis_lock_ratio))
        self.smooth_alpha = float(config.get("smooth_alpha", self.smooth_alpha))
        self.inertia_decay = max(0.0, min(0.95, float(config.get("inertia_decay", self.inertia_decay))))

    def reset(self) -> None:
        self._candidate_since = None
        self._exit_since = None
        self._active = False
        self._anchor = None
        self._smooth_delta = (0.0, 0.0)
        self._velocity = (0.0, 0.0)
        self._accum_v = 0.0
        self._accum_h = 0.0

    def is_scroll_posture(self, hand: NormalizedHand, relaxed: bool = False) -> bool:
        """True when index and middle fingers are extended while ring and pinky are curled."""
        ext = hand.fingers_extended
        if not (ext.get("index", False) and ext.get("middle", False)):
            return False
        if not relaxed:
            if ext.get("ring", False) or ext.get("pinky", False):
                return False
        elif ext.get("ring", False) and ext.get("pinky", False):
            # Allow brief single-finger lift during a fast swipe, exit only on full open palm.
            return False
        # Ensure thumb is not pinching either finger (prevents pinch/scroll collision)
        if hand.thumb_index_ratio() < 0.45 or hand.thumb_middle_ratio() < 0.45:
            return False
        # Keep index and middle reasonably together to distinguish from wide peace/open hand
        return hand.pinch_distances_norm.get("index_middle", 0.0) < (1.05 if relaxed else 0.95)

    def check_activation(self, hand: NormalizedHand, timestamp: float) -> bool:
        if not self._active:
            posture = self.is_scroll_posture(hand, relaxed=False)
            self._exit_since = None
            if posture:
                if self._candidate_since is None:
                    self._candidate_since = timestamp
                if (timestamp - self._candidate_since) >= self.confirm_s:
                    self._active = True
                    self._anchor = self._midpoint(hand)
                    self._smooth_delta = (0.0, 0.0)
                    self._velocity = (0.0, 0.0)
                    self._accum_v = 0.0
                    self._accum_h = 0.0
                    return True
            else:
                self._candidate_since = None
            return False

        # Currently active: relaxed exit hysteresis prevents dropping mid-swipe.
        if self.is_scroll_posture(hand, relaxed=True):
            self._exit_since = None
            return True
        if self._exit_since is None:
            self._exit_since = timestamp
        if (timestamp - self._exit_since) >= self.exit_confirm_s:
            self.reset()
            return False
        return True

    @staticmethod
    def _midpoint(hand: NormalizedHand) -> tuple[float, float]:
        lm = hand.landmarks_2d_iso
        # Normalize back X only for directional deltas; isotropic makes V/H sensitivity equal
        return (
            0.5 * (float(lm[8, 0]) + float(lm[12, 0])),
            0.5 * (float(lm[8, 1]) + float(lm[12, 1])),
        )

    def compute_scroll_steps(self, hand: NormalizedHand) -> tuple[int, int]:
        """Return ``(horizontal_steps, vertical_steps)`` wheel notches since previous update."""
        pos = self._midpoint(hand)
        if self._anchor is None:
            self._anchor = pos
            return (0, 0)

        dx = pos[0] - self._anchor[0]
        dy = pos[1] - self._anchor[1]
        self._anchor = pos

        if abs(dx) < self.dead_zone:
            dx = 0.0
        if abs(dy) < self.dead_zone:
            dy = 0.0

        # Exponential smoothing of delta removes jitter while staying responsive.
        a = self.smooth_alpha
        sdx = a * dx + (1.0 - a) * self._smooth_delta[0]
        sdy = a * dy + (1.0 - a) * self._smooth_delta[1]

        # Apply gentle swipe inertia when fingers slow down right after a fast flick.
        if dx == 0.0 and dy == 0.0 and self.inertia_decay > 0.0:
            vx, vy = self._velocity[0] * self.inertia_decay, self._velocity[1] * self.inertia_decay
            if abs(vx) < 0.0012:
                vx = 0.0
            if abs(vy) < 0.0012:
                vy = 0.0
            self._velocity = (vx, vy)
            if abs(vx) > abs(sdx):
                sdx = vx
            if abs(vy) > abs(sdy):
                sdy = vy
        else:
            self._velocity = (sdx, sdy)
        self._smooth_delta = (sdx, sdy)

        # Axis locking prevents accidental diagonal scrolling
        if abs(sdy) >= abs(sdx) * self.axis_lock_ratio:
            sdx = 0.0
        elif abs(sdx) >= abs(sdy) * self.axis_lock_ratio:
            sdy = 0.0

        # Standard wheel sign: positive vertical notch scrolls UP (fingers moving UP = negative dy)
        sign = 1.0 if self.natural_direction else -1.0
        # Scale by hand size so scroll speed feels consistent regardless of camera distance
        scale = max(0.08, hand.scale.reference_scale)
        self._accum_v += (sdy / scale) * self.vertical_sensitivity * sign
        self._accum_h += (sdx / scale) * self.horizontal_sensitivity

        v_steps = int(self._accum_v)
        h_steps = int(self._accum_h)
        self._accum_v -= v_steps
        self._accum_h -= h_steps
        return (h_steps, v_steps)
