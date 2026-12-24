"""Hysteresis-based pinch detection for thumb-index and thumb-middle gestures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..mathematics.normalization import NormalizedHand


@dataclass(slots=True)
class PinchReading:
    index_ratio: float
    middle_ratio: float
    index_active: bool
    middle_active: bool
    index_just_pressed: bool
    index_just_released: bool
    middle_just_pressed: bool
    middle_just_released: bool
    index_hold_s: float
    middle_hold_s: float


class PinchDetector:
    """Detects thumb-index and thumb-middle pinches with hysteresis & debounce.

    Separate activation and release ratios eliminate chatter around the threshold,
    and temporal confirmation filters brief accidental finger crossings.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.index_activate_ratio = float(cfg.get("index_activate_ratio", 0.34))
        self.index_release_ratio = float(cfg.get("index_release_ratio", 0.46))
        self.middle_activate_ratio = float(cfg.get("middle_activate_ratio", 0.36))
        self.middle_release_ratio = float(cfg.get("middle_release_ratio", 0.48))
        self.confirm_s = float(cfg.get("confirm_s", 0.045))
        self.release_confirm_s = float(cfg.get("release_confirm_s", 0.035))
        self.right_click_confirm_s = float(cfg.get("right_click_confirm_s", 0.075))

        self._idx_active = False
        self._idx_candidate_since: float | None = None
        self._idx_release_since: float | None = None
        self._idx_active_since: float | None = None

        self._mid_active = False
        self._mid_candidate_since: float | None = None
        self._mid_release_since: float | None = None
        self._mid_active_since: float | None = None

    def update_config(self, config: dict[str, Any]) -> None:
        self.index_activate_ratio = float(config.get("index_activate_ratio", self.index_activate_ratio))
        self.index_release_ratio = max(
            self.index_activate_ratio + 0.06,
            float(config.get("index_release_ratio", self.index_release_ratio)),
        )
        self.middle_activate_ratio = float(config.get("middle_activate_ratio", self.middle_activate_ratio))
        self.middle_release_ratio = max(
            self.middle_activate_ratio + 0.06,
            float(config.get("middle_release_ratio", self.middle_release_ratio)),
        )
        self.confirm_s = float(config.get("confirm_s", self.confirm_s))
        self.release_confirm_s = float(config.get("release_confirm_s", self.release_confirm_s))
        self.right_click_confirm_s = float(config.get("right_click_confirm_s", self.right_click_confirm_s))

    def reset(self) -> None:
        self._idx_active = False
        self._idx_candidate_since = None
        self._idx_release_since = None
        self._idx_active_since = None
        self._mid_active = False
        self._mid_candidate_since = None
        self._mid_release_since = None
        self._mid_active_since = None

    def _step_hysteresis(
        self,
        ratio: float,
        active: bool,
        activate_thr: float,
        release_thr: float,
        confirm_s: float,
        cand_since: float | None,
        rel_since: float | None,
        act_since: float | None,
        timestamp: float,
    ) -> tuple[bool, bool, bool, float | None, float | None, float | None]:
        just_pressed = False
        just_released = False
        if not active:
            rel_since = None
            if ratio <= activate_thr:
                if cand_since is None:
                    cand_since = timestamp
                if (timestamp - cand_since) >= confirm_s:
                    active = True
                    just_pressed = True
                    act_since = timestamp
                    cand_since = None
            else:
                cand_since = None
        else:
            cand_since = None
            if ratio >= release_thr:
                if rel_since is None:
                    rel_since = timestamp
                if (timestamp - rel_since) >= self.release_confirm_s:
                    active = False
                    just_released = True
                    act_since = None
                    rel_since = None
            else:
                rel_since = None
        return active, just_pressed, just_released, cand_since, rel_since, act_since

    def update(self, hand: NormalizedHand, timestamp: float) -> PinchReading:
        idx_ratio = hand.thumb_index_ratio()
        mid_ratio = hand.thumb_middle_ratio()

        # Prevent thumb-middle pinch from falsely firing when index is clearly closer (pinching).
        # Also block middle pinch if user is already holding an index pinch.
        idx_candidate_closer = idx_ratio < (mid_ratio * 0.90)
        eff_mid_ratio = mid_ratio if (not self._idx_active and not idx_candidate_closer) else 9.9
        eff_idx_ratio = idx_ratio if not self._mid_active else 9.9

        (
            self._idx_active,
            idx_pressed,
            idx_released,
            self._idx_candidate_since,
            self._idx_release_since,
            self._idx_active_since,
        ) = self._step_hysteresis(
            eff_idx_ratio,
            self._idx_active,
            self.index_activate_ratio,
            self.index_release_ratio,
            self.confirm_s,
            self._idx_candidate_since,
            self._idx_release_since,
            self._idx_active_since,
            timestamp,
        )

        # Require ring & pinky not all flat in a wide fist? Actually middle-thumb pinch can have
        # ring/pinky relaxed or extended (OK-like gesture), so no overly rigid constraint.
        (
            self._mid_active,
            mid_pressed,
            mid_released,
            self._mid_candidate_since,
            self._mid_release_since,
            self._mid_active_since,
        ) = self._step_hysteresis(
            eff_mid_ratio,
            self._mid_active,
            self.middle_activate_ratio,
            self.middle_release_ratio,
            self.right_click_confirm_s,
            self._mid_candidate_since,
            self._mid_release_since,
            self._mid_active_since,
            timestamp,
        )

        idx_hold = (timestamp - self._idx_active_since) if (self._idx_active and self._idx_active_since is not None) else 0.0
        mid_hold = (timestamp - self._mid_active_since) if (self._mid_active and self._mid_active_since is not None) else 0.0

        return PinchReading(
            index_ratio=idx_ratio,
            middle_ratio=mid_ratio,
            index_active=self._idx_active,
            middle_active=self._mid_active,
            index_just_pressed=idx_pressed,
            index_just_released=idx_released,
            middle_just_pressed=mid_pressed,
            middle_just_released=mid_released,
            index_hold_s=idx_hold,
            middle_hold_s=mid_hold,
        )

    @property
    def index_pinched(self) -> bool:
        return self._idx_active

    @property
    def middle_pinched(self) -> bool:
        return self._mid_active
