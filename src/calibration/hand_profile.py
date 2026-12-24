"""Serializable per-user calibration profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class HandCalibrationProfile:
    """Estimated hand geometry and comfort parameters saved per user."""

    name: str = "default"
    dominant_hand: str = "Right"
    camera_index: int = 0
    hand_scale_ref: float = 0.22
    palm_width_ref: float = 0.14
    palm_length_ref: float = 0.18
    pinch_activate_ratio: float = 0.34
    pinch_release_ratio: float = 0.46
    middle_pinch_activate_ratio: float = 0.36
    middle_pinch_release_ratio: float = 0.48
    natural_jitter_norm: float = 0.004
    active_region: dict[str, float] = field(
        default_factory=lambda: {"x_min": 0.14, "y_min": 0.14, "x_max": 0.86, "y_max": 0.86}
    )
    preferred_sensitivity: float = 1.0
    preferred_min_cutoff: float = 1.1
    preferred_beta: float = 0.045
    zoom_step_ratio: float = 0.06
    scroll_sensitivity: float = 18.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HandCalibrationProfile":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        prof = cls(**filtered)

        # Validate & clamp fields loaded from local JSON so corrupt files cannot crash runtime.
        prof.dominant_hand = "Left" if str(prof.dominant_hand).lower() == "left" else "Right"
        prof.camera_index = max(0, int(prof.camera_index))
        prof.pinch_activate_ratio = max(0.15, min(0.65, float(prof.pinch_activate_ratio)))
        prof.pinch_release_ratio = max(prof.pinch_activate_ratio + 0.06, min(0.85, float(prof.pinch_release_ratio)))
        prof.middle_pinch_activate_ratio = max(0.15, min(0.65, float(prof.middle_pinch_activate_ratio)))
        prof.middle_pinch_release_ratio = max(
            prof.middle_pinch_activate_ratio + 0.06,
            min(0.85, float(prof.middle_pinch_release_ratio)),
        )
        prof.preferred_sensitivity = max(0.4, min(2.5, float(prof.preferred_sensitivity)))
        prof.preferred_min_cutoff = max(0.1, min(4.0, float(prof.preferred_min_cutoff)))
        prof.preferred_beta = max(0.0, min(0.5, float(prof.preferred_beta)))
        prof.zoom_step_ratio = max(0.02, min(0.25, float(prof.zoom_step_ratio)))
        prof.scroll_sensitivity = max(5.0, min(45.0, float(prof.scroll_sensitivity)))

        raw_ar = prof.active_region if isinstance(prof.active_region, dict) else {}
        xmin = max(0.0, min(0.9, float(raw_ar.get("x_min", 0.14))))
        ymin = max(0.0, min(0.9, float(raw_ar.get("y_min", 0.14))))
        xmax = max(xmin + 0.05, min(1.0, float(raw_ar.get("x_max", 0.86))))
        ymax = max(ymin + 0.05, min(1.0, float(raw_ar.get("y_max", 0.86))))
        prof.active_region = {"x_min": xmin, "y_min": ymin, "x_max": xmax, "y_max": ymax}
        return prof

    def to_config_override(self) -> dict[str, Any]:
        """Convert this profile into a config deep-merge override dictionary."""
        horiz_scroll = round(max(5.0, self.scroll_sensitivity * (16.0 / 18.0)), 1)
        return {
            "camera": {"device_index": self.camera_index},
            "tracking": {"dominant_hand": self.dominant_hand},
            "cursor": {
                "active_region": dict(self.active_region),
                "sensitivity": self.preferred_sensitivity,
                "smoothing": {
                    "min_cutoff": self.preferred_min_cutoff,
                    "beta": self.preferred_beta,
                },
            },
            "gestures": {
                "pinch": {
                    "index_activate_ratio": self.pinch_activate_ratio,
                    "index_release_ratio": self.pinch_release_ratio,
                    "middle_activate_ratio": self.middle_pinch_activate_ratio,
                    "middle_release_ratio": self.middle_pinch_release_ratio,
                },
                "scroll": {
                    "vertical_sensitivity": self.scroll_sensitivity,
                    "horizontal_sensitivity": horiz_scroll,
                },
                "zoom": {"step_ratio": self.zoom_step_ratio},
            },
        }
