"""Safety, emergency stop, simulation isolation, watchdog, and calibration persistence tests."""

from __future__ import annotations

import time
from pathlib import Path

from src.calibration.calibrator import CalibrationSession, CalibrationStep
from src.calibration.profile_manager import ProfileManager
from src.controllers.keyboard import KeyboardController
from src.controllers.mouse import SimulationMouseController
from src.controllers.windows import WindowController
from src.controllers.zoom import ZoomController
from src.engine.action_dispatcher import ActionDispatcher
from src.engine.safety_manager import SafetyManager
from src.gestures.gesture_state import ActionType, GestureAction
from src.mathematics.coordinate_mapping import CoordinateMapper, MonitorInfo
from tests.fixtures import make_detection, make_result


def test_emergency_stop_releases_buttons_and_disables_control() -> None:
    mouse = SimulationMouseController()
    kb = KeyboardController(simulation=True)
    win = WindowController(simulation=True)
    zoom = ZoomController(kb, mouse, simulation=True)
    mapper = CoordinateMapper(monitors=[MonitorInfo(0, "P", 0, 0, 1920, 1080, True, 1.0)])
    disp = ActionDispatcher(mapper, mouse, kb, win, zoom, control_enabled=True, simulation_mode=True)

    disp.dispatch([GestureAction(ActionType.MOUSE_DOWN, 1.0, {"button": "left"})])
    assert mouse._left_held is True

    triggered = []
    sm = SafetyManager(
        emergency_hotkey="",
        toggle_pause_hotkey="",
        on_emergency_stop=lambda: (disp.set_control_enabled(False), triggered.append(True)),
    )
    sm.trigger_emergency_stop()
    assert triggered == [True]
    assert disp.control_enabled is False
    assert mouse._left_held is False
    assert sm.emergency_triggered is True


def test_disabled_control_never_sends_mouse_clicks() -> None:
    mouse = SimulationMouseController()
    kb = KeyboardController(simulation=True)
    win = WindowController(simulation=True)
    zoom = ZoomController(kb, mouse, simulation=True)
    mapper = CoordinateMapper(monitors=[MonitorInfo(0, "P", 0, 0, 1920, 1080, True, 1.0)])
    disp = ActionDispatcher(mapper, mouse, kb, win, zoom, control_enabled=False, simulation_mode=True)

    disp.dispatch([
        GestureAction(ActionType.LEFT_CLICK, 1.0),
        GestureAction(ActionType.RIGHT_CLICK, 1.1),
        GestureAction(ActionType.MOUSE_DOWN, 1.2),
        GestureAction(ActionType.SCROLL, 1.3, {"dx": 0, "dy": -2}),
    ])
    assert mouse.events == []


def test_watchdog_trips_on_stalled_heartbeat() -> None:
    tripped = []
    sm = SafetyManager(
        emergency_hotkey="",
        toggle_pause_hotkey="",
        watchdog_timeout_s=0.20,
        on_watchdog_trip=lambda elapsed: tripped.append(elapsed),
    )
    sm.start()
    try:
        sm.set_armed(True)
        time.sleep(0.55)
        assert len(tripped) >= 1
    finally:
        sm.stop()


def test_calibration_session_and_profile_persistence(tmp_path: Path) -> None:
    session = CalibrationSession(profile_name="TestUser", dominant_hand="Left")
    session.step = CalibrationStep.OPEN_PALM
    for i in range(20):
        session.ingest(make_result([make_detection("open_palm", i * 0.03, scale=0.24, handedness="Left")], i * 0.03))
    session.step = CalibrationStep.PINCH_SAMPLES
    for i in range(20):
        session.ingest(make_result([make_detection("pinch_index", i * 0.03, scale=0.24, handedness="Left", pinch_gap=0.05)], i * 0.03))
    session.step = CalibrationStep.ACTIVE_REGION
    for i in range(25):
        cx = 0.2 + (i % 5) * 0.15
        cy = 0.2 + (i // 5) * 0.15
        session.ingest(make_result([make_detection("point", i * 0.03, center=(cx, cy), handedness="Left")], i * 0.03))

    profile = session.build_profile()
    assert profile.dominant_hand == "Left"
    assert profile.pinch_activate_ratio < profile.pinch_release_ratio

    pm = ProfileManager(directory=tmp_path)
    pm.save(profile)
    assert "TestUser" in pm.list_profiles()
    loaded = pm.load("TestUser")
    assert loaded.pinch_activate_ratio == profile.pinch_activate_ratio
    assert pm.delete("TestUser") is True
