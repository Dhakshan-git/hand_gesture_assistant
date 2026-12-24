"""Real-time webcam and tracking quality assessment."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class CameraQualityMetrics:
    sharpness: float = 0.0          # Variance of Laplacian
    brightness: float = 0.0         # Mean luminance 0..255
    exposure_ok: bool = True
    overexposed_ratio: float = 0.0  # Fraction of pixels >= 250
    underexposed_ratio: float = 0.0 # Fraction of pixels <= 12
    fps: float = 0.0
    dropped_ratio: float = 0.0
    tracking_confidence: float = 0.0
    temporal_consistency: float = 1.0
    hands_visible: int = 0
    score: float = 1.0              # Composite 0..1 quality score
    is_reliable: bool = True
    warnings: list[str] = field(default_factory=list)


class CameraQualityMonitor:
    """Evaluates image quality, FPS, dropped frames, and tracking stability."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.min_sharpness = float(cfg.get("min_sharpness", 35.0))
        self.min_brightness = float(cfg.get("min_brightness", 35.0))
        self.max_brightness = float(cfg.get("max_brightness", 235.0))
        self.min_fps = float(cfg.get("min_fps", 12.0))
        self.max_dropped_ratio = float(cfg.get("max_dropped_ratio", 0.35))
        self.poor_quality_grace_s = float(cfg.get("poor_quality_grace_s", 0.25))
        self.recovery_stable_s = float(cfg.get("recovery_stable_s", 0.35))

        self._timestamps: collections.deque[float] = collections.deque(maxlen=60)
        self._poor_since: float | None = None
        self._good_since: float | None = None
        self._is_reliable = True
        self._last_metrics = CameraQualityMetrics()

    def evaluate_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        fps: float | None = None,
        dropped_frames: int = 0,
        total_frames: int = 1,
        tracking_confidence: float = 1.0,
        temporal_consistency: float = 1.0,
        hands_visible: int = 0,
        brightness: float | None = None,
        sharpness: float | None = None,
        target_fps: float = 25.0,
        enhanced_brightness: float | None = None,
    ) -> CameraQualityMetrics:
        """Compute quality metrics cheaply using a downsampled grayscale image."""
        self._timestamps.append(timestamp)
        if fps is None:
            if len(self._timestamps) >= 2:
                span = self._timestamps[-1] - self._timestamps[0]
                fps = (len(self._timestamps) - 1) / max(span, 1e-6)
            else:
                fps = 0.0

        # Downsample 2x or 4x for sub-millisecond quality evaluation
        step = 4 if max(frame_bgr.shape[:2]) >= 640 else 2
        small = frame_bgr[::step, ::step]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if brightness is None:
            brightness = float(np.mean(gray))
        if sharpness is None:
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        over_ratio = float(np.mean(gray >= 250))
        under_ratio = float(np.mean(gray <= 12))
        exposure_ok = (
            self.min_brightness <= brightness <= self.max_brightness
            and over_ratio < 0.30
            and under_ratio < 0.55
        )
        dropped_ratio = min(1.0, dropped_frames / max(1, total_frames))

        warnings: list[str] = []
        frame_ok = True
        if brightness < self.min_brightness:
            warnings.append("Low lighting")
            # Allow adaptive enhancement to keep controls live when tracking stays confident.
            recovered_by_fx = (
                enhanced_brightness is not None
                and enhanced_brightness >= self.min_brightness
                and hands_visible > 0
                and tracking_confidence >= 0.55
            )
            if not recovered_by_fx:
                frame_ok = False
        elif under_ratio >= 0.55:
            warnings.append("Severe underexposure")
            frame_ok = False
        elif brightness > self.max_brightness or over_ratio >= 0.30:
            warnings.append("Overexposed image")
            frame_ok = False
        if sharpness < self.min_sharpness:
            warnings.append("Blurry camera image")
            if sharpness < self.min_sharpness * 0.5:
                frame_ok = False
        if fps > 0.0 and len(self._timestamps) >= 15 and fps < self.min_fps:
            warnings.append(f"Low FPS ({fps:.0f})")
        if total_frames >= 20 and dropped_ratio > self.max_dropped_ratio:
            warnings.append("High frame drops")
        if hands_visible > 0 and tracking_confidence < 0.45:
            warnings.append("Low tracking confidence")
            frame_ok = False
        if hands_visible > 0 and temporal_consistency < 0.40:
            warnings.append("Unstable landmarks")
            frame_ok = False

        # Hysteresis prevents flickering warning/pause states on transient blur
        if frame_ok:
            self._poor_since = None
            if self._good_since is None:
                self._good_since = timestamp
            if not self._is_reliable and (timestamp - self._good_since) >= self.recovery_stable_s:
                self._is_reliable = True
        else:
            self._good_since = None
            if self._poor_since is None:
                self._poor_since = timestamp
            if self._is_reliable and (timestamp - self._poor_since) >= self.poor_quality_grace_s:
                self._is_reliable = False

        # Composite score 0..1
        b_score = 1.0 if exposure_ok else max(0.0, 1.0 - abs(brightness - 125.0) / 125.0)
        s_score = min(1.0, sharpness / max(1.0, self.min_sharpness * 2.5))
        f_score = min(1.0, fps / max(1.0, target_fps)) if fps > 0 else 0.5
        t_score = 0.5 * tracking_confidence + 0.5 * temporal_consistency if hands_visible > 0 else 0.75
        score = float(np.clip(0.25 * b_score + 0.20 * s_score + 0.15 * f_score + 0.40 * t_score, 0.0, 1.0))

        metrics = CameraQualityMetrics(
            sharpness=sharpness,
            brightness=brightness,
            exposure_ok=exposure_ok,
            overexposed_ratio=over_ratio,
            underexposed_ratio=under_ratio,
            fps=fps,
            dropped_ratio=dropped_ratio,
            tracking_confidence=tracking_confidence,
            temporal_consistency=temporal_consistency,
            hands_visible=hands_visible,
            score=score,
            is_reliable=self._is_reliable,
            warnings=warnings,
        )
        self._last_metrics = metrics
        return metrics

    @property
    def last_metrics(self) -> CameraQualityMetrics:
        return self._last_metrics
