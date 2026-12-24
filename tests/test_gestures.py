"""End-to-end synthetic landmark sequence tests for all AETHER gestures."""

from __future__ import annotations

import numpy as np
import pytest

from src.gestures.gesture_engine import GestureEngine
from src.gestures.gesture_state import ActionType, GestureState
from tests.fixtures import make_detection, make_result


def _run_sequence(engine: GestureEngine, frames: list[tuple[float, list]]) -> list:
    all_actions = []
    for i, (t, hands) in enumerate(frames):
        out = engine.process(make_result(hands, timestamp=t, frame_id=i + 1))
        all_actions.extend(out.actions)
    return all_actions


@pytest.mark.parametrize("scale,handedness", [(0.11, "Right"), (0.22, "Right"), (0.34, "Left"), (0.19, "Left")])
def test_pointer_and_left_click_across_hands(scale: float, handedness: str) -> None:
    eng = GestureEngine({"dominant_hand": handedness})
    frames = []
    t = 0.0
    # Aim with index finger
    for _ in range(5):
        frames.append((t, [make_detection("point", t, scale=scale, handedness=handedness)]))
        t += 0.033
    # Quick pinch and release
    for _ in range(4):
        frames.append((t, [make_detection("pinch_index", t, scale=scale, handedness=handedness, pinch_gap=0.06)]))
        t += 0.033
    for _ in range(4):
        frames.append((t, [make_detection("point", t, scale=scale, handedness=handedness)]))
        t += 0.033
    # Allow double-click window to flush single click
    t += 0.50
    frames.append((t, [make_detection("point", t, scale=scale, handedness=handedness)]))

    actions = _run_sequence(eng, frames)
    types = [a.action_type for a in actions]
    assert ActionType.MOVE_CURSOR in types
    assert ActionType.LEFT_CLICK in types
    assert ActionType.DOUBLE_CLICK not in types


def test_double_click_detection() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    for _ in range(2):
        for _ in range(3):
            frames.append((t, [make_detection("pinch_index", t, pinch_gap=0.05)]))
            t += 0.033
        for _ in range(3):
            frames.append((t, [make_detection("point", t)]))
            t += 0.033

    actions = _run_sequence(eng, frames)
    types = [a.action_type for a in actions]
    assert ActionType.DOUBLE_CLICK in types
    assert ActionType.LEFT_CLICK not in types


def test_right_click_thumb_middle_pinch() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    for _ in range(4):
        frames.append((t, [make_detection("point", t)]))
        t += 0.033
    for _ in range(5):
        frames.append((t, [make_detection("pinch_middle", t, pinch_gap=0.05)]))
        t += 0.033
    for _ in range(3):
        frames.append((t, [make_detection("point", t)]))
        t += 0.033

    actions = _run_sequence(eng, frames)
    assert any(a.action_type == ActionType.RIGHT_CLICK for a in actions)


def test_drag_hold_move_and_release() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    # Hold pinch beyond drag_hold_s (0.26s) and move right
    for i in range(18):
        cx = 0.40 + i * 0.015
        frames.append((t, [make_detection("pinch_index", t, center=(cx, 0.50), pinch_gap=0.05)]))
        t += 0.033
    # Release pinch
    for _ in range(4):
        frames.append((t, [make_detection("point", t, center=(0.67, 0.50))]))
        t += 0.033

    actions = _run_sequence(eng, frames)
    types = [a.action_type for a in actions]
    assert ActionType.MOUSE_DOWN in types
    assert ActionType.MOUSE_UP in types
    assert types.index(ActionType.MOUSE_DOWN) < types.index(ActionType.MOUSE_UP)
    assert not eng.mouse_button_held


def test_vertical_and_horizontal_scrolling() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    # Enter scroll posture & move vertically
    for i in range(12):
        cy = 0.55 - i * 0.022
        frames.append((t, [make_detection("scroll_two_finger", t, center=(0.50, cy))]))
        t += 0.033
    # Move horizontally
    for i in range(10):
        cx = 0.50 + i * 0.025
        frames.append((t, [make_detection("scroll_two_finger", t, center=(cx, 0.30))]))
        t += 0.033

    actions = _run_sequence(eng, frames)
    scrolls = [a.payload for a in actions if a.action_type == ActionType.SCROLL]
    assert any(s["dy"] != 0 for s in scrolls)
    assert any(s["dx"] != 0 for s in scrolls)


def test_two_handed_zoom_in_and_out() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    # Spread hands apart -> zoom in
    for i in range(12):
        sep = 0.16 + i * 0.020
        h1 = make_detection("pinch_index", t, center=(0.5 - sep, 0.5), handedness="Left", track_id=1, pinch_gap=0.05)
        h2 = make_detection("pinch_index", t, center=(0.5 + sep, 0.5), handedness="Right", track_id=2, pinch_gap=0.05)
        frames.append((t, [h1, h2]))
        t += 0.033
    # Move closer -> zoom out
    for i in range(12):
        sep = 0.38 - i * 0.020
        h1 = make_detection("pinch_index", t, center=(0.5 - sep, 0.5), handedness="Left", track_id=1, pinch_gap=0.05)
        h2 = make_detection("pinch_index", t, center=(0.5 + sep, 0.5), handedness="Right", track_id=2, pinch_gap=0.05)
        frames.append((t, [h1, h2]))
        t += 0.033

    actions = _run_sequence(eng, frames)
    zooms = [a.payload["steps"] for a in actions if a.action_type == ActionType.ZOOM]
    assert any(z > 0 for z in zooms)
    assert any(z < 0 for z in zooms)
    # Two-handed zoom must NEVER trigger single-hand clicks
    assert not any(a.action_type in (ActionType.LEFT_CLICK, ActionType.DOUBLE_CLICK) for a in actions)


def test_two_handed_window_grab_move_and_resize() -> None:
    eng = GestureEngine()
    frames = []
    t = 0.0
    for i in range(14):
        shift = i * 0.012
        sep = 0.18 + i * 0.010
        h1 = make_detection("fist", t, center=(0.45 + shift - sep, 0.50), handedness="Left", track_id=1)
        h2 = make_detection("fist", t, center=(0.45 + shift + sep, 0.50), handedness="Right", track_id=2)
        frames.append((t, [h1, h2]))
        t += 0.033

    actions = _run_sequence(eng, frames)
    types = [a.action_type for a in actions]
    assert ActionType.WINDOW_GRAB_START in types
    transforms = [a.payload for a in actions if a.action_type == ActionType.WINDOW_TRANSFORM]
    assert any(tr["dx_norm"] > 0 for tr in transforms)
    assert any(tr["dspan_ratio"] > 0 for tr in transforms)


def test_fist_pause_and_open_palm_resume() -> None:
    eng = GestureEngine()
    t = 0.0
    for _ in range(18):  # ~0.59s > 0.45s hold
        eng.process(make_result([make_detection("fist", t)], t))
        t += 0.033
    assert eng.state == GestureState.PAUSED

    for _ in range(26):  # ~0.85s > 0.70s hold
        eng.process(make_result([make_detection("open_palm", t)], t))
        t += 0.033
    assert eng.state == GestureState.IDLE


def test_accidental_brief_pinch_and_noise_rejected() -> None:
    eng = GestureEngine()
    rng = np.random.default_rng(7)
    t = 0.0
    actions = []
    # 1-frame accidental pinch should NOT trigger click (confirm_s = 0.045s)
    for _ in range(3):
        out = eng.process(make_result([make_detection("point", t, noise_std=0.002, rng=rng)], t))
        actions.extend(out.actions)
        t += 0.033
    out = eng.process(make_result([make_detection("pinch_index", t, pinch_gap=0.05)], t))
    actions.extend(out.actions)
    t += 0.020
    for _ in range(5):
        out = eng.process(make_result([make_detection("point", t, noise_std=0.002, rng=rng)], t))
        actions.extend(out.actions)
        t += 0.033
    t += 0.50
    out = eng.process(make_result([make_detection("point", t)], t))
    actions.extend(out.actions)

    assert not any(a.action_type in (ActionType.LEFT_CLICK, ActionType.MOUSE_DOWN) for a in actions)
