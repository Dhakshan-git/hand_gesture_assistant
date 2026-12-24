"""Tests for hybrid velocity-gated hover lock, universal palm click, two-hand trigger, and swipe scroll."""

from __future__ import annotations

import time

from src.controllers.hover_detector import NO_HOVER_TARGET, HoverElementDetector, HoverTarget
from src.gestures.gesture_engine import GestureEngine
from src.gestures.gesture_state import ActionType, GestureState
from src.gestures.scroll import ScrollDetector
from tests.fixtures import make_detection, make_result


def _hybrid_engine() -> GestureEngine:
    return GestureEngine({
        "gestures": {
            "enabled": {
                "hover_palm": True,
                "two_hand_trigger": True,
                "left_click": True,
                "right_click": True,
                "pointer": True,
                "scroll": True,
            },
            "hover_palm": {
                "enabled": True,
                "pause_s": 2.0,
                "intent_delay_s": 0.30,
                "max_speed_norm_s": 0.22,
                "palm_confirm_s": 0.12,
                "click_cooldown_s": 0.5,
                "rearm_after_leave_s": 0.2,
                "universal_palm_click": True,
            },
            "two_hand_trigger": {
                "enabled": True,
                "palm_confirm_s": 0.10,
                "cooldown_s": 0.25,
            },
        }
    })


def test_fast_movement_glides_over_clickable_elements_without_pausing() -> None:
    eng = _hybrid_engine()
    btn = HoverTarget(is_clickable=True, key=("uia", 50000, 100, 100, 220, 140), control_type=50000, name="Tab", source="uia")
    t = 0.0
    for i in range(15):
        cx = 0.20 + i * 0.04  # ~1.2 norm/s >> 0.22 max_speed_norm_s
        out = eng.process(make_result([make_detection("point", t, center=(cx, 0.5))], t), hover_target=btn)
        assert out.state == GestureState.POINTER_ACTIVE
        assert out.hover_intent_progress == 0.0
        t += 0.033


def test_stop_first_dwell_locks_for_2s_and_palm_clicks() -> None:
    eng = _hybrid_engine()
    btn = HoverTarget(is_clickable=True, key=("uia", 50000, 100, 100, 220, 140), control_type=50000, name="Submit", source="uia")

    t = 0.0
    locked_out = None
    saw_charging = False
    for _ in range(15):
        out = eng.process(make_result([make_detection("point", t, center=(0.5, 0.5))], t), hover_target=btn)
        if 0.0 < out.hover_intent_progress < 1.0:
            saw_charging = True
        if out.state == GestureState.HOVER_LOCKED:
            locked_out = out
            break
        t += 0.033

    assert saw_charging is True
    assert locked_out is not None
    assert locked_out.hover_pause_remaining_s == 2.0
    assert any(a.action_type == ActionType.LOCK_ANCHOR for a in locked_out.actions)

    # Hold steady 0.8s -> stays paused with countdown.
    t += 0.8
    out2 = eng.process(make_result([make_detection("point", t, center=(0.5, 0.5))], t), hover_target=btn)
    assert out2.state == GestureState.HOVER_LOCKED
    assert 1.1 < out2.hover_pause_remaining_s < 1.3

    # Show Open Palm -> clicks immediately after palm_confirm_s.
    clicked = False
    for _ in range(6):
        t += 0.033
        out = eng.process(make_result([make_detection("open_palm", t, center=(0.5, 0.5))], t), hover_target=btn)
        if any(a.action_type == ActionType.LEFT_CLICK and a.payload.get("source") == "hover_palm" for a in out.actions):
            clicked = True
            assert out.state == GestureState.IDLE
            break
    assert clicked is True


def test_hover_pause_expires_after_2s_and_rearms_after_leaving() -> None:
    eng = _hybrid_engine()
    eng.hover_intent_delay_s = 0.0  # Enter lock immediately to test timeout/rearm.
    btn = HoverTarget(is_clickable=True, key=("uia", 50000, 10, 10, 90, 40), control_type=50000, name="Open", source="uia")

    t = 0.0
    out = eng.process(make_result([make_detection("point", t)], t), hover_target=btn)
    assert out.state == GestureState.HOVER_LOCKED

    t += 2.05
    out_exp = eng.process(make_result([make_detection("point", t)], t), hover_target=btn)
    assert out_exp.state == GestureState.POINTER_ACTIVE
    assert any(a.action_type == ActionType.RELEASE_ANCHOR for a in out_exp.actions)

    t += 0.25
    eng.process(make_result([make_detection("point", t)], t), hover_target=NO_HOVER_TARGET)
    t += 0.30
    eng.process(make_result([make_detection("point", t)], t), hover_target=NO_HOVER_TARGET)
    t += 0.05
    out_again = eng.process(make_result([make_detection("point", t)], t), hover_target=btn)
    assert out_again.state == GestureState.HOVER_LOCKED


def test_universal_pre_anchored_palm_click_works_anywhere_once_per_hold() -> None:
    eng = _hybrid_engine()
    t = 0.0
    eng.process(make_result([make_detection("point", t, center=(0.5, 0.5))], t), hover_target=NO_HOVER_TARGET)

    actions = []
    for _ in range(15):
        t += 0.033
        out = eng.process(make_result([make_detection("open_palm", t, center=(0.5, 0.5))], t), hover_target=NO_HOVER_TARGET)
        actions.extend(out.actions)

    types = [a.action_type for a in actions]
    assert ActionType.LOCK_ANCHOR in types
    clicks = [a for a in actions if a.action_type == ActionType.LEFT_CLICK]
    assert len(clicks) == 1
    assert clicks[0].payload.get("source") == "palm_click"
    assert types.index(ActionType.LOCK_ANCHOR) < types.index(ActionType.LEFT_CLICK)


def test_two_hand_aim_and_trigger_pinch_and_palm() -> None:
    eng = _hybrid_engine()
    t = 0.0
    # Dominant right hand aims steadily; left off-hand pinches -> instant LEFT_CLICK.
    clicks = []
    for _ in range(6):
        dom = make_detection("point", t, center=(0.65, 0.5), handedness="Right", track_id=1)
        off = make_detection("pinch_index", t, center=(0.25, 0.5), handedness="Left", track_id=2, pinch_gap=0.05)
        out = eng.process(make_result([dom, off], t), hover_target=NO_HOVER_TARGET)
        clicks.extend(a for a in out.actions if a.action_type == ActionType.LEFT_CLICK)
        t += 0.033
    assert any(c.payload.get("source") == "two_hand_trigger" for c in clicks)

    # Cooldown then off-hand open palm flash -> instant LEFT_CLICK without breaking dominant aim.
    t += 0.35
    palm_clicks = []
    for _ in range(6):
        dom = make_detection("point", t, center=(0.65, 0.5), handedness="Right", track_id=1)
        off = make_detection("open_palm", t, center=(0.25, 0.5), handedness="Left", track_id=2)
        out = eng.process(make_result([dom, off], t), hover_target=NO_HOVER_TARGET)
        palm_clicks.extend(a for a in out.actions if a.action_type == ActionType.LEFT_CLICK)
        t += 0.033
    assert any(c.payload.get("source") == "two_hand_palm" for c in palm_clicks)

    # Cooldown then off-hand middle pinch -> RIGHT_CLICK.
    t += 0.35
    rclicks = []
    for _ in range(6):
        dom = make_detection("point", t, center=(0.65, 0.5), handedness="Right", track_id=1)
        off = make_detection("pinch_middle", t, center=(0.25, 0.5), handedness="Left", track_id=2, pinch_gap=0.05)
        out = eng.process(make_result([dom, off], t), hover_target=NO_HOVER_TARGET)
        rclicks.extend(a for a in out.actions if a.action_type == ActionType.RIGHT_CLICK)
        t += 0.033
    assert any(c.payload.get("source") == "two_hand_trigger" for c in rclicks)

    # Cooldown then off-hand closed fist while dominant hand aims -> single DOUBLE_CLICK!
    t += 0.35
    dclicks = []
    for _ in range(12):
        dom = make_detection("point", t, center=(0.65, 0.5), handedness="Right", track_id=1)
        off = make_detection("fist", t, center=(0.25, 0.5), handedness="Left", track_id=2)
        out = eng.process(make_result([dom, off], t), hover_target=NO_HOVER_TARGET)
        dclicks.extend(a for a in out.actions if a.action_type == ActionType.DOUBLE_CLICK)
        assert out.state != GestureState.WINDOW_MANIPULATION
        t += 0.033
    assert len(dclicks) == 1
    assert dclicks[0].payload.get("source") == "two_hand_fist"


def test_both_hands_fist_still_triggers_window_grab_not_double_click() -> None:
    eng = _hybrid_engine()
    t = 0.0
    dclicks = []
    win_grabs = []
    for _ in range(12):
        h1 = make_detection("fist", t, center=(0.3, 0.5), handedness="Left", track_id=1)
        h2 = make_detection("fist", t, center=(0.7, 0.5), handedness="Right", track_id=2)
        out = eng.process(make_result([h1, h2], t), hover_target=NO_HOVER_TARGET)
        dclicks.extend(a for a in out.actions if a.action_type == ActionType.DOUBLE_CLICK)
        win_grabs.extend(a for a in out.actions if a.action_type == ActionType.WINDOW_GRAB_START)
        t += 0.033
    assert dclicks == []
    assert len(win_grabs) >= 1


def test_drag_anti_shake_reduces_jitter_substantially() -> None:
    import numpy as np

    from src.mathematics.coordinate_mapping import ActiveRegion, CoordinateMapper, MonitorInfo

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.004, size=(60, 2))
    mon = [MonitorInfo(0, "P", 0, 0, 1920, 1080, True, 1.0)]

    m_norm = CoordinateMapper(monitors=mon, active_region=ActiveRegion(0, 0, 1, 1), edge_overscan=0.0, dead_zone_px=1.6, min_cutoff=1.1, beta=0.045)
    m_drag = CoordinateMapper(monitors=mon, active_region=ActiveRegion(0, 0, 1, 1), edge_overscan=0.0, dead_zone_px=1.6, min_cutoff=1.1, beta=0.045)

    xs_norm = [m_norm.map_point(0.5 + float(dx), 0.5 + float(dy), i * 0.033, dragging=False)[0] for i, (dx, dy) in enumerate(noise)]
    xs_drag = [m_drag.map_point(0.5 + float(dx), 0.5 + float(dy), i * 0.033, dragging=True)[0] for i, (dx, dy) in enumerate(noise)]
    assert np.std(xs_drag[10:]) < np.std(xs_norm[10:])


def test_drag_uses_palm_center_delta_so_tip_jitter_does_not_shake_cursor() -> None:
    eng = _hybrid_engine()
    t = 0.0
    # Hold pinch long enough to enter DRAGGING
    for _ in range(12):
        eng.process(make_result([make_detection("pinch_index", t, center=(0.5, 0.5), pinch_gap=0.05)], t))
        t += 0.033
    assert eng.state == GestureState.DRAGGING

    # Keep palm completely still while jiggling fingertip landmark 8 violently (+/-0.025)
    xs = []
    for i in range(6):
        d = make_detection("pinch_index", t, center=(0.5, 0.5), pinch_gap=0.05)
        d.landmarks[8, 0] += 0.025 if (i % 2 == 0) else -0.025
        out = eng.process(make_result([d], t))
        for a in out.actions:
            if a.action_type == ActionType.MOVE_CURSOR:
                assert a.payload.get("dragging") is True
                xs.append(a.payload["norm"][0])
        t += 0.033
    # Palm did not move, so emitted drag cursor stays rock-steady!
    assert max(xs) - min(xs) < 1e-6


def test_two_finger_swipe_interrupts_hover_lock_and_scrolls_naturally() -> None:
    eng = _hybrid_engine()
    eng.hover_intent_delay_s = 0.0
    btn = HoverTarget(is_clickable=True, key=("hand", 5, 5), name="Link", source="cursor_hand")
    t = 0.0
    out = eng.process(make_result([make_detection("point", t)], t), hover_target=btn)
    assert out.state == GestureState.HOVER_LOCKED

    saw_scroll = False
    for i in range(10):
        t += 0.033
        out = eng.process(
            make_result([make_detection("scroll_two_finger", t, center=(0.5, 0.55 - i * 0.025))], t),
            hover_target=btn,
        )
        if out.state == GestureState.SCROLLING:
            saw_scroll = True
    assert saw_scroll is True


def test_scroll_detector_swipe_inertia_continues_after_hand_stops() -> None:
    sd = ScrollDetector({
        "confirm_s": 0.05,
        "exit_confirm_s": 0.18,
        "vertical_sensitivity": 24.0,
        "dead_zone": 0.005,
        "natural_direction": True,
        "inertia_decay": 0.88,
    })
    t = 0.0
    for _ in range(4):
        sd.check_activation(make_detection("scroll_two_finger", t, center=(0.5, 0.60)).normalized, t)
        t += 0.033

    swipe_steps = []
    for i in range(6):
        d = make_detection("scroll_two_finger", t, center=(0.5, 0.60 - i * 0.04))
        swipe_steps.append(sd.compute_scroll_steps(d.normalized)[1])
        t += 0.033
    assert any(s < 0 for s in swipe_steps)

    stationary = make_detection("scroll_two_finger", t, center=(0.5, 0.40)).normalized
    inertia_steps = [sd.compute_scroll_steps(stationary)[1] for _ in range(8)]
    assert any(s < 0 for s in inertia_steps)


def test_hover_detector_background_probe() -> None:
    target = HoverTarget(is_clickable=True, key=("uia", 50000, 0, 0, 50, 30), name="OK", source="uia")
    det = HoverElementDetector(poll_interval_s=0.03, probe_fn=lambda x, y: target if x > 100 else NO_HOVER_TARGET)
    det.start()
    try:
        det.set_active(True)
        det.set_cursor_pos((200, 50))
        time.sleep(0.12)
        assert det.current_target.is_clickable is True
        assert det.current_target.name == "OK"
        det.set_cursor_pos((20, 50))
        time.sleep(0.12)
        assert det.current_target.is_clickable is False
    finally:
        det.stop()
