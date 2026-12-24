"""Two-handed pinch-to-zoom detector using relative distance changes."""

from __future__ import annotations

import math
from typing import Any

from ..mathematics.normalization import NormalizedHand
from .pointer import PointerDetector


class ZoomDetector:
    """Detects simultaneous pinches on both hands and outputs relative zoom steps."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.confirm_s = float(cfg.get("confirm_s", 0.12))
        self.step_ratio = float(cfg.get("step_ratio", 0.06))
        self.min_hand_separation = float(cfg.get("min_hand_separation", 0.08))
        self.pinch_activate_ratio = float(cfg.get("pinch_activate_ratio", 0.42))
        self.pinch_release_ratio = float(cfg.get("pinch_release_ratio", 0.56))

        self._pointer = PointerDetector()
        self._candidate_since: float | None = None
        self._active = False
        self._anchor_dist: float | None = None
        self._accum_steps = 0.0

    def update_config(self, config: dict[str, Any]) -> None:
        self.confirm_s = float(config.get("confirm_s", self.confirm_s))
        self.step_ratio = max(0.02, float(config.get("step_ratio", self.step_ratio)))
        self.min_hand_separation = float(config.get("min_hand_separation", self.min_hand_separation))
        if "pinch_activate_ratio" in config:
            self.pinch_activate_ratio = float(config["pinch_activate_ratio"])
        if "pinch_release_ratio" in config:
            self.pinch_release_ratio = float(config["pinch_release_ratio"])

    def reset(self) -> None:
        self._candidate_since = None
        self._active = False
        self._anchor_dist = None
        self._accum_steps = 0.0

    @staticmethod
    def _pinch_center(hand: NormalizedHand) -> tuple[float, float]:
        lm = hand.landmarks_2d_iso
        return (
            0.5 * (float(lm[4, 0]) + float(lm[8, 0])),
            0.5 * (float(lm[4, 1]) + float(lm[8, 1])),
        )

    def _pair_distance(self, h1: NormalizedHand, h2: NormalizedHand) -> float:
        p1 = self._pinch_center(h1)
        p2 = self._pinch_center(h2)
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def both_pinching(self, h1: NormalizedHand, h2: NormalizedHand) -> bool:
        if self._pointer.is_closed_fist(h1) or self._pointer.is_closed_fist(h2):
            return False
        thr = self.pinch_release_ratio if self._active else self.pinch_activate_ratio
        return h1.thumb_index_ratio() <= thr and h2.thumb_index_ratio() <= thr

    def check_activation(
        self,
        h1: NormalizedHand,
        h2: NormalizedHand,
        timestamp: float,
    ) -> bool:
        dist = self._pair_distance(h1, h2)
        pinching = self.both_pinching(h1, h2) and dist >= self.min_hand_separation

        if not self._active:
            if pinching:
                if self._candidate_since is None:
                    self._candidate_since = timestamp
                if (timestamp - self._candidate_since) >= self.confirm_s:
                    self._active = True
                    self._anchor_dist = dist
                    self._accum_steps = 0.0
                    return True
            else:
                self._candidate_since = None
            return False

        if not pinching:
            self.reset()
            return False
        return True

    def compute_zoom_steps(self, h1: NormalizedHand, h2: NormalizedHand) -> tuple[int, float]:
        """Return ``(steps, relative_ratio_delta)``.

        Positive steps = zoom in (hands spreading apart).
        Negative steps = zoom out (hands moving closer).
        """
        dist = self._pair_distance(h1, h2)
        if self._anchor_dist is None or self._anchor_dist < 1e-4:
            self._anchor_dist = max(dist, 1e-4)
            return (0, 0.0)

        rel_change = (dist - self._anchor_dist) / self._anchor_dist
        # Smooth incremental steps using log ratio so zoom-in and zoom-out feel symmetric
        log_change = math.log(max(dist, 1e-4) / max(self._anchor_dist, 1e-4))
        self._accum_steps += log_change / self.step_ratio
        self._anchor_dist = dist

        steps = int(self._accum_steps)
        self._accum_steps -= steps
        return (steps, rel_change)
