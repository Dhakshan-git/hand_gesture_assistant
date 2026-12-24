"""Finite-state machine transition, hysteresis, and tracking-loss safety tests."""

from __future__ import annotations

from src.gestures.gesture_engine import GestureEngine
from src.gestures.gesture_state import ActionType, GestureState
from tests.fixtures import make_detection, make_result


def test_tracking_loss_during_drag_immediately_releases_button() -> None:
    eng = GestureEngine()
    t = 0.0
    # Start and hold drag
    for i in range(14):
        eng.process(make_result([make_detection("pinch_index", t, center=(0.4 + i * 0.01, 0.5), pinch_gap=0.05)], t))
        t += 0.033
    assert eng.state == GestureState.DRAGGING
    assert eng.mouse_button_held is True

    # Hand vanishes abruptly (occlusion / tracking failure)
    t += 0.12
    out = eng.process(make_result([], t))
    assert out.state == GestureState.TRACKING_LOST
    assert eng.mouse_button_held is False
    assert any(a.action_type == ActionType.MOUSE_UP for a in out.actions)


def test_pinch_hysteresis_prevents_chatter() -> None:
    eng = GestureEngine()
    # activate = 0.34, release = 0.46
    t = 0.0
    # Press cleanly
    for _ in range(4):
        eng.process(make_result([make_detection("pinch_index", t, pinch_gap=0.04)], t))
        t += 0.033
    assert eng.pinch.index_pinched is True

    # Oscillate slightly between activate & release — must remain latched!
    for gap in (0.14, 0.18, 0.22, 0.16, 0.24):
        d = make_detection("pinch_index", t, pinch_gap=gap)
        if d.normalized and d.normalized.thumb_index_ratio() < 0.46:
            eng.process(make_result([d], t))
            assert eng.pinch.index_pinched is True
        t += 0.033


def test_low_quality_suppresses_clicks_and_releases_hold() -> None:
    eng = GestureEngine()
    t = 0.0
    for _ in range(4):
        out = eng.process(make_result([make_detection("pinch_index", t, pinch_gap=0.04)], t), quality_ok=False, quality_warning="Low lighting")
        t += 0.033
        assert not any(a.action_type in (ActionType.LEFT_CLICK, ActionType.MOUSE_DOWN) for a in out.actions)
        assert out.cursor_norm is None
