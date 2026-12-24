"""Regression tests for config validation, gesture FSM edge cases, relative mapping, and runtime."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from src.calibration.hand_profile import HandCalibrationProfile
from src.calibration.profile_manager import safe_profile_stem
from src.config_loader import (
    clear_active_override,
    deep_merge,
    load_config,
    save_active_override,
    validate_config,
)
from src.controllers.mouse import SimulationMouseController
from src.engine.runtime import AetherRuntime
from src.gestures.gesture_engine import GestureEngine
from src.gestures.gesture_state import ActionType, GestureState
from src.mathematics.coordinate_mapping import ActiveRegion, CoordinateMapper, MonitorInfo
from src.mathematics.geometry import estimate_hand_orientation, to_aspect_corrected
from tests.fixtures import make_detection, make_hand_landmarks, make_result


def test_config_validation_and_override_persistence(tmp_path: Path) -> None:
    bad = {
        "camera": {"device_index": -2, "fps": 999},
        "cursor": {
            "mode": "invalid",
            "sensitivity": 99.0,
            "active_region": {"x_min": 0.8, "y_min": 0.8, "x_max": 0.2, "y_max": 0.2},
        },
        "gestures": {"pinch": {"index_activate_ratio": 0.5, "index_release_ratio": 0.3}},
        "safety": {"watchdog_timeout_s": 0.01},
    }
    clean = validate_config(bad)
    assert clean["camera"]["device_index"] == 0
    assert clean["camera"]["fps"] == 120
    assert clean["cursor"]["mode"] == "absolute"
    assert clean["cursor"]["active_region"]["x_max"] > clean["cursor"]["active_region"]["x_min"]
    assert clean["gestures"]["pinch"]["index_release_ratio"] > clean["gestures"]["pinch"]["index_activate_ratio"]
    assert clean["safety"]["watchdog_timeout_s"] >= 0.2

    ov_path = tmp_path / "active_profile.json"
    save_active_override({"cursor": {"sensitivity": 1.4}}, path=ov_path)
    save_active_override({"cursor": {"dead_zone_px": 2.5}}, path=ov_path)
    merged = deep_merge({"cursor": {"sensitivity": 1.0}}, load_config(ov_path))
    assert merged["cursor"]["sensitivity"] == 1.4
    assert merged["cursor"]["dead_zone_px"] == 2.5
    clear_active_override(path=ov_path)
    assert not ov_path.exists()


def test_hand_profile_validation_and_horizontal_scroll_override() -> None:
    prof = HandCalibrationProfile.from_dict({
        "name": "My Hand",
        "pinch_activate_ratio": 0.45,
        "pinch_release_ratio": 0.30,
        "active_region": {"x_min": 0.9},
        "scroll_sensitivity": 27.0,
    })
    assert prof.pinch_release_ratio > prof.pinch_activate_ratio
    assert prof.active_region["x_max"] > prof.active_region["x_min"]
    ov = prof.to_config_override()
    assert "horizontal_sensitivity" in ov["gestures"]["scroll"]
    assert safe_profile_stem("My Hand") == "My_Hand"


def test_no_delayed_left_click_inside_active_drag() -> None:
    eng = GestureEngine()
    t = 0.0
    for _ in range(3):
        eng.process(make_result([make_detection("pinch_index", t, pinch_gap=0.05)], t))
        t += 0.033
    for _ in range(3):
        eng.process(make_result([make_detection("point", t)], t))
        t += 0.033

    actions = []
    for i in range(20):
        out = eng.process(make_result([make_detection("pinch_index", t, center=(0.5 + i * 0.015, 0.5), pinch_gap=0.05)], t))
        actions.extend((out.state, a.action_type) for a in out.actions)
        t += 0.033

    assert (GestureState.DRAGGING, ActionType.MOUSE_DOWN) in actions
    assert not any(at == ActionType.LEFT_CLICK for _, at in actions)


def test_quick_click_flushes_when_hand_exits_before_double_click_window() -> None:
    eng = GestureEngine()
    t = 0.0
    for _ in range(3):
        eng.process(make_result([make_detection("pinch_index", t, pinch_gap=0.05)], t))
        t += 0.033
    for _ in range(3):
        eng.process(make_result([make_detection("point", t)], t))
        t += 0.033

    t += 0.20
    out = eng.process(make_result([], t))
    assert any(a.action_type == ActionType.LEFT_CLICK for a in out.actions)


def test_zoom_thresholds_sync_on_update_config_and_manual_pause_no_flicker() -> None:
    eng = GestureEngine()
    eng.update_config({"pinch": {"index_activate_ratio": 0.50, "index_release_ratio": 0.60}})
    assert eng.zoom.pinch_activate_ratio == pytest.approx(0.56)
    assert eng.zoom.pinch_release_ratio == pytest.approx(0.68)

    eng.force_pause(0.0)
    states = []
    for i in range(30):
        t = i * 0.033
        out = eng.process(make_result([make_detection("open_palm", t)], t), allow_gesture_resume=False)
        states.append(out.state)
    assert all(s == GestureState.PAUSED for s in states)


def test_relative_cursor_mode_does_not_stall_or_lose_distance() -> None:
    mapper = CoordinateMapper(
        monitors=[MonitorInfo(0, "P", 0, 0, 1920, 1080, True, 1.0)],
        mode="relative",
        active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0),
        edge_overscan=0.0,
        dead_zone_px=1.6,
        min_cutoff=1.1,
        beta=0.045,
    )
    p0 = mapper.map_point(0.3, 0.5, 0.0)
    for i in range(1, 201):
        p1 = mapper.map_point(0.3 + i * 0.0005, 0.5, i * 0.033)
    # Previously stalled at 0px due to filtered feedback inside dead zone!
    assert (p1[0] - p0[0]) > 150


def test_geometry_palm_facing_and_aspect_z() -> None:
    for hand in ("Right", "Left"):
        lm = make_hand_landmarks("open_palm", handedness=hand, aspect_ratio=16.0 / 9.0)
        orient = estimate_hand_orientation(lm, handedness=hand)
        assert orient["palm_facing"] > 0.9

    pts = np.array([[0.5, 0.5, 0.25]], dtype=np.float64)
    iso = to_aspect_corrected(pts, aspect_ratio=2.0)
    assert math.isclose(iso[0, 0], 1.0)
    assert math.isclose(iso[0, 1], 0.5)
    assert math.isclose(iso[0, 2], 0.5)


def test_runtime_simulation_toggle_disarms_and_stop_is_idempotent() -> None:
    rt = AetherRuntime(
        config={"app": {"simulation_mode": True, "start_active": False}},
        mouse_controller=SimulationMouseController(),
    )
    rt.set_control_enabled(True)
    assert rt.control_enabled is True
    # Turning off simulation mode must disarm OS control back to standby.
    rt.set_simulation_mode(False)
    assert rt.simulation_mode is False
    assert rt.control_enabled is False
    rt.set_max_fps_mode(True, persist=False)
    assert rt.max_fps_mode is True
    assert rt.preprocessor.mode == "off"
    assert rt.camera.fps >= 60
    rt.set_max_fps_mode(False, persist=False)
    assert rt.max_fps_mode is False
    assert rt.preprocessor.mode == "adaptive"
    rt.stop()
    rt.stop()


def test_download_model_rejects_non_https_urls() -> None:
    spec = importlib.util.spec_from_file_location(
        "download_model",
        Path(__file__).resolve().parent.parent / "scripts" / "download_model.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(ValueError):
        mod._validate_url("http://example.com/model.task")
    with pytest.raises(ValueError):
        mod._validate_url("file:///C:/tmp/model.task")
    mod._validate_url("https://storage.googleapis.com/mediapipe-models/test.task")
