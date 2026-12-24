"""Conflict resolution priority tests."""

from __future__ import annotations

from src.gestures.conflict_resolver import ConflictResolver, GestureCandidates
from src.gestures.gesture_state import GestureState


def test_drag_cannot_trigger_scroll_or_zoom() -> None:
    r = ConflictResolver()
    c = GestureCandidates(
        tracking_ok=True,
        two_hands_visible=True,
        wants_drag=True,
        wants_scroll=True,
        wants_zoom=True,
        wants_pointer=True,
    )
    assert r.resolve(GestureState.DRAGGING, c) == GestureState.DRAGGING


def test_two_hand_zoom_beats_single_hand_click_and_scroll() -> None:
    r = ConflictResolver()
    c = GestureCandidates(
        tracking_ok=True,
        two_hands_visible=True,
        wants_zoom=True,
        wants_index_pinch=True,
        wants_scroll=True,
        wants_pointer=True,
    )
    assert r.resolve(GestureState.POINTER_ACTIVE, c) == GestureState.ZOOMING


def test_two_hand_window_grab_beats_zoom() -> None:
    r = ConflictResolver()
    c = GestureCandidates(
        tracking_ok=True,
        two_hands_visible=True,
        wants_window_grab=True,
        wants_zoom=True,
    )
    assert r.resolve(GestureState.IDLE, c) == GestureState.WINDOW_MANIPULATION


def test_tracking_loss_overrides_all_active_states() -> None:
    r = ConflictResolver()
    for state in GestureState:
        assert r.resolve(state, GestureCandidates(tracking_ok=False, wants_drag=True)) == GestureState.TRACKING_LOST


def test_pause_requires_explicit_resume() -> None:
    r = ConflictResolver()
    c = GestureCandidates(tracking_ok=True, wants_pointer=True, wants_index_pinch=True)
    assert r.resolve(GestureState.PAUSED, c) == GestureState.PAUSED
    c.wants_resume = True
    assert r.resolve(GestureState.PAUSED, c) == GestureState.IDLE
