"""Tests for tracking confidence, identity persistence, preprocessing, quality, and debug overlay."""

from __future__ import annotations

import numpy as np

from src.camera.preprocessing import FramePreprocessor
from src.camera.quality_monitor import CameraQualityMonitor
from src.diagnostics.debug_view import draw_debug_overlay
from src.tracking.confidence import ConfidenceEvaluator
from src.tracking.hand_identity import HandIdentityTracker
from tests.fixtures import make_detection


def test_confidence_rejected_jump_does_not_poison_baseline() -> None:
    ce = ConfidenceEvaluator(max_landmark_jump=0.20)
    d0 = make_detection("point", 0.0, center=(0.15, 0.5), track_id=1)
    d_bad = make_detection("point", 0.01, center=(0.85, 0.5), track_id=1)
    d_back = make_detection("point", 0.02, center=(0.15, 0.5), track_id=1)

    assert ce.evaluate(d0, 0.0).is_valid is True
    bad = ce.evaluate(d_bad, 0.01)
    assert bad.is_valid is False
    assert bad.reason == "unstable landmark jump"
    assert ce.evaluate(d_back, 0.02).is_valid is True


def test_hand_identity_survives_single_slow_frame() -> None:
    tracker = HandIdentityTracker(max_lost_ms=220.0)
    d1 = make_detection("point", 0.0, center=(0.5, 0.5))
    out1 = tracker.update([d1], 0.0)
    tid = out1[0].track_id

    # Simulate a 350ms slow frame (> max_lost_ms) with the same hand still in view.
    d2 = make_detection("point", 0.35, center=(0.52, 0.5))
    out2 = tracker.update([d2], 0.35)
    assert out2[0].track_id == tid


def test_preprocessor_roi_enhances_only_hand_region_and_caches_stats() -> None:
    dark = np.full((240, 320, 3), 40, dtype=np.uint8)
    pre = FramePreprocessor({
        "enabled": True,
        "mode": "adaptive",
        "gamma_correction": True,
        "roi_enabled": True,
    })
    out = pre.process(dark, roi_box=(40, 40, 100, 100))
    assert "roi" in pre.last_applied_ops
    assert pre.last_brightness is not None and pre.last_brightness < 45.0
    assert pre.last_sharpness is not None
    # Outside ROI stays untouched; inside ROI is brightened.
    assert int(out[0, 0, 0]) == 40
    assert int(out[80, 80, 0]) > 40


def test_quality_monitor_flags_underexposure_and_allows_fx_recovery() -> None:
    qm = CameraQualityMonitor({"poor_quality_grace_s": 0.05, "min_brightness": 35.0, "min_sharpness": 30.0})
    dark = np.full((240, 320, 3), 20, dtype=np.uint8)

    # Without enhancement recovery, low lighting eventually marks frame unreliable.
    qm.evaluate_frame(dark, timestamp=0.0, hands_visible=1, tracking_confidence=0.9, sharpness=80.0)
    m = qm.evaluate_frame(dark, timestamp=0.2, hands_visible=1, tracking_confidence=0.9, sharpness=80.0)
    assert m.is_reliable is False
    assert "Low lighting" in m.warnings

    # With adaptive FX recovery and confident tracking, quality recovers.
    qm.recovery_stable_s = 0.05
    qm.evaluate_frame(dark, timestamp=0.3, hands_visible=1, tracking_confidence=0.9, sharpness=80.0, enhanced_brightness=115.0)
    m2 = qm.evaluate_frame(dark, timestamp=0.4, hands_visible=1, tracking_confidence=0.9, sharpness=80.0, enhanced_brightness=115.0)
    assert m2.is_reliable is True


def test_quality_monitor_flags_severe_underexposure_high_contrast() -> None:
    qm = CameraQualityMonitor({"poor_quality_grace_s": 0.05, "min_brightness": 35.0})
    # 70% black (<=12), 30% bright white (255) -> mean ~76 (>35) but under_ratio=0.70 (>=0.55)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[:, 140:] = 255
    qm.evaluate_frame(frame, timestamp=0.0)
    m = qm.evaluate_frame(frame, timestamp=0.2)
    assert m.exposure_ok is False
    assert m.is_reliable is False
    assert "Severe underexposure" in m.warnings


def test_debug_overlay_handles_empty_handedness_and_narrow_frame() -> None:
    frame = np.zeros((160, 220, 3), dtype=np.uint8)
    det = make_detection("point", 0.0)
    det.handedness = ""
    out = draw_debug_overlay(
        frame,
        [det],
        state_name="POINTER_ACTIVE",
        gesture_label="Very Long Gesture Status Label",
        quality_ok=False,
        quality_warnings=["Extremely long warning message that must truncate cleanly"],
        fps=30.0,
        latency_ms=14.2,
    )
    assert out.shape == frame.shape
