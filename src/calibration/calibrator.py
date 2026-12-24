"""Interactive calibration sample collector and threshold estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..tracking.landmark_model import TrackingResult
from .hand_profile import HandCalibrationProfile


class CalibrationStep(Enum):
    CAMERA_SELECT = "camera_select"
    DOMINANT_HAND = "dominant_hand"
    OPEN_PALM = "open_palm"
    PINCH_SAMPLES = "pinch_samples"
    SCROLL_SAMPLE = "scroll_sample"
    ZOOM_SAMPLE = "zoom_sample"
    ACTIVE_REGION = "active_region"
    PRECISION_TEST = "precision_test"
    COMPLETE = "complete"


@dataclass(slots=True)
class CalibrationSession:
    """Collects landmark statistics across calibration steps and builds a profile."""

    profile_name: str = "My Hand"
    dominant_hand: str = "Right"
    camera_index: int = 0
    step: CalibrationStep = CalibrationStep.CAMERA_SELECT

    palm_scales: list[float] = field(default_factory=list)
    palm_widths: list[float] = field(default_factory=list)
    palm_lengths: list[float] = field(default_factory=list)
    open_pinch_ratios: list[float] = field(default_factory=list)
    closed_pinch_ratios: list[float] = field(default_factory=list)
    jitter_positions: list[tuple[float, float]] = field(default_factory=list)
    region_points: list[tuple[float, float]] = field(default_factory=list)
    scroll_velocities: list[float] = field(default_factory=list)
    zoom_spans: list[float] = field(default_factory=list)
    _last_scroll_y: float | None = None

    def reset_samples(self) -> None:
        self.palm_scales.clear()
        self.palm_widths.clear()
        self.palm_lengths.clear()
        self.open_pinch_ratios.clear()
        self.closed_pinch_ratios.clear()
        self.jitter_positions.clear()
        self.region_points.clear()
        self.scroll_velocities.clear()
        self.zoom_spans.clear()
        self._last_scroll_y = None

    def ingest(self, result: TrackingResult) -> str:
        """Process one tracking result for the current calibration step."""
        if not result.hands:
            return "No hand detected — bring your hand into view."

        dom = result.get_hand(self.dominant_hand) or result.hands[0]
        if dom.normalized is None:
            return "Waiting for stable hand normalization..."
        n = dom.normalized

        if self.step == CalibrationStep.OPEN_PALM:
            self.palm_scales.append(n.scale.reference_scale)
            self.palm_widths.append(n.scale.palm_width)
            self.palm_lengths.append(n.scale.palm_length)
            self.open_pinch_ratios.append(n.thumb_index_ratio())
            tip = dom.landmarks[8]
            self.jitter_positions.append((float(tip[0]), float(tip[1])))
            return f"Open palm samples: {len(self.palm_scales)} / 35"

        if self.step == CalibrationStep.PINCH_SAMPLES:
            r = n.thumb_index_ratio()
            self.closed_pinch_ratios.append(r)
            return f"Pinch samples: {len(self.closed_pinch_ratios)} / 45 (ratio {r:.2f})"

        if self.step == CalibrationStep.SCROLL_SAMPLE:
            y = float(0.5 * (dom.landmarks[8, 1] + dom.landmarks[12, 1]))
            if self._last_scroll_y is not None:
                self.scroll_velocities.append(abs(y - self._last_scroll_y))
            self._last_scroll_y = y
            return f"Scroll samples: {len(self.scroll_velocities)} / 30"

        if self.step == CalibrationStep.ZOOM_SAMPLE:
            if len(result.hands) >= 2:
                h1, h2 = result.hands[0], result.hands[1]
                p1 = 0.5 * (h1.landmarks[4, :2] + h1.landmarks[8, :2])
                p2 = 0.5 * (h2.landmarks[4, :2] + h2.landmarks[8, :2])
                self.zoom_spans.append(float(np.linalg.norm(p2 - p1)))
                return f"Two-hand zoom samples: {len(self.zoom_spans)} / 30"
            return "Show BOTH hands pinching and gently move them apart and closer."

        if self.step == CalibrationStep.ACTIVE_REGION:
            tip = dom.landmarks[8]
            self.region_points.append((float(tip[0]), float(tip[1])))
            return f"Region samples: {len(self.region_points)} / 50"

        return "Ready."

    def build_profile(self) -> HandCalibrationProfile:
        """Compute robust per-user thresholds from collected samples."""
        profile = HandCalibrationProfile(
            name=self.profile_name,
            dominant_hand=self.dominant_hand,
            camera_index=self.camera_index,
        )

        if self.palm_scales:
            profile.hand_scale_ref = round(float(np.median(self.palm_scales)), 4)
        if self.palm_widths:
            profile.palm_width_ref = round(float(np.median(self.palm_widths)), 4)
        if self.palm_lengths:
            profile.palm_length_ref = round(float(np.median(self.palm_lengths)), 4)

        # Estimate pinch hysteresis thresholds from the gap between open and closed ratios
        if self.closed_pinch_ratios:
            arr = np.asarray(self.closed_pinch_ratios, dtype=np.float64)
            closed_low = float(np.percentile(arr, 20))
            open_high = (
                float(np.percentile(self.open_pinch_ratios, 30))
                if self.open_pinch_ratios
                else max(closed_low + 0.35, float(np.percentile(arr, 85)))
            )
            spread = max(0.18, open_high - closed_low)
            act = float(np.clip(closed_low + 0.28 * spread, 0.22, 0.50))
            rel = float(np.clip(max(act + 0.10, closed_low + 0.52 * spread), act + 0.08, 0.65))
            profile.pinch_activate_ratio = round(act, 3)
            profile.pinch_release_ratio = round(rel, 3)
            profile.middle_pinch_activate_ratio = round(min(0.55, act + 0.02), 3)
            profile.middle_pinch_release_ratio = round(min(0.68, rel + 0.02), 3)

        # Estimate natural hand jitter and tune One Euro min_cutoff
        if len(self.jitter_positions) >= 8:
            pts = np.asarray(self.jitter_positions, dtype=np.float64)
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            jitter = float(np.median(diffs))
            profile.natural_jitter_norm = round(jitter, 5)
            if jitter > 0.006:
                profile.preferred_min_cutoff = 0.80
                profile.preferred_beta = 0.032
            elif jitter < 0.0025:
                profile.preferred_min_cutoff = 1.45
                profile.preferred_beta = 0.060
            else:
                profile.preferred_min_cutoff = 1.10
                profile.preferred_beta = 0.045

        # Estimate comfortable movement rectangle using 5th-95th percentiles
        if len(self.region_points) >= 15:
            rpts = np.asarray(self.region_points, dtype=np.float64)
            xmin = float(np.clip(np.percentile(rpts[:, 0], 5), 0.05, 0.40))
            xmax = float(np.clip(np.percentile(rpts[:, 0], 95), 0.60, 0.95))
            ymin = float(np.clip(np.percentile(rpts[:, 1], 5), 0.05, 0.40))
            ymax = float(np.clip(np.percentile(rpts[:, 1], 95), 0.60, 0.95))
            if xmax - xmin >= 0.25 and ymax - ymin >= 0.25:
                profile.active_region = {
                    "x_min": round(xmin, 3),
                    "y_min": round(ymin, 3),
                    "x_max": round(xmax, 3),
                    "y_max": round(ymax, 3),
                }

        # Estimate comfortable zoom step size
        if len(self.zoom_spans) >= 10:
            span_range = float(np.percentile(self.zoom_spans, 95) - np.percentile(self.zoom_spans, 5))
            profile.zoom_step_ratio = round(float(np.clip(span_range * 0.14, 0.04, 0.10)), 3)

        if len(self.scroll_velocities) >= 10:
            med_v = float(np.percentile(self.scroll_velocities, 75))
            if med_v > 1e-4:
                profile.scroll_sensitivity = round(float(np.clip(0.28 / med_v, 10.0, 32.0)), 1)

        return profile
