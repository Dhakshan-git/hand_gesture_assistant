"""Explicit finite-state machine states, actions, and transition rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GestureState(Enum):
    IDLE = "IDLE"
    POINTER_ACTIVE = "POINTER_ACTIVE"
    HOVER_LOCKED = "HOVER_LOCKED"
    PINCH_PENDING = "PINCH_PENDING"
    DRAGGING = "DRAGGING"
    SCROLLING = "SCROLLING"
    ZOOMING = "ZOOMING"
    WINDOW_MANIPULATION = "WINDOW_MANIPULATION"
    PAUSED = "PAUSED"
    TRACKING_LOST = "TRACKING_LOST"


class ActionType(Enum):
    MOVE_CURSOR = "move_cursor"
    LOCK_ANCHOR = "lock_anchor"
    RELEASE_ANCHOR = "release_anchor"
    LEFT_CLICK = "left_click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    SCROLL = "scroll"
    ZOOM = "zoom"
    WINDOW_GRAB_START = "window_grab_start"
    WINDOW_TRANSFORM = "window_transform"
    WINDOW_GRAB_END = "window_grab_end"
    RELEASE_ALL = "release_all"
    STATE_CHANGED = "state_changed"


# Explicit transition table enforcing FSM integrity.
ALLOWED_TRANSITIONS: dict[GestureState, frozenset[GestureState]] = {
    GestureState.IDLE: frozenset({
        GestureState.POINTER_ACTIVE,
        GestureState.HOVER_LOCKED,
        GestureState.PINCH_PENDING,
        GestureState.SCROLLING,
        GestureState.ZOOMING,
        GestureState.WINDOW_MANIPULATION,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.POINTER_ACTIVE: frozenset({
        GestureState.IDLE,
        GestureState.HOVER_LOCKED,
        GestureState.PINCH_PENDING,
        GestureState.SCROLLING,
        GestureState.ZOOMING,
        GestureState.WINDOW_MANIPULATION,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.HOVER_LOCKED: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.PINCH_PENDING,
        GestureState.SCROLLING,
        GestureState.ZOOMING,
        GestureState.WINDOW_MANIPULATION,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.PINCH_PENDING: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.DRAGGING,
        GestureState.ZOOMING,
        GestureState.WINDOW_MANIPULATION,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.DRAGGING: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.SCROLLING: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.ZOOMING,
        GestureState.WINDOW_MANIPULATION,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.ZOOMING: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.WINDOW_MANIPULATION: frozenset({
        GestureState.IDLE,
        GestureState.POINTER_ACTIVE,
        GestureState.PAUSED,
        GestureState.TRACKING_LOST,
    }),
    GestureState.PAUSED: frozenset({
        GestureState.IDLE,
        GestureState.TRACKING_LOST,
    }),
    GestureState.TRACKING_LOST: frozenset({
        GestureState.IDLE,
        GestureState.PAUSED,
    }),
}


@dataclass(slots=True)
class GestureAction:
    """Single OS-level or engine-level intent produced by the GestureEngine."""

    action_type: ActionType
    timestamp: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GestureFrameOutput:
    """Complete output of evaluating one tracking frame in the FSM."""

    state: GestureState
    previous_state: GestureState
    gesture_label: str
    actions: list[GestureAction] = field(default_factory=list)
    cursor_norm: tuple[float, float] | None = None
    pinch_ratio: float | None = None
    middle_pinch_ratio: float | None = None
    mouse_button_held: bool = False
    quality_warning: str = ""
    confidence: float = 0.0
    hover_pause_remaining_s: float = 0.0
    hover_target_name: str = ""
    hover_intent_progress: float = 0.0
