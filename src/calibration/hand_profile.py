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
        return cls(**filtered)

    def to_config_override(self) -> dict[str, Any]:
        """Convert this profile into a config deep-merge override dictionary."""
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
                "scroll": {"vertical_sensitivity": self.scroll_sensitivity},
                "zoom": {"step_ratio": self.zoom_step_ratio},
            },
        }
