"""Priority-based conflict resolution between competing gesture candidates."""

from __future__ import annotations

from dataclasses import dataclass

from .gesture_state import GestureState


@dataclass(slots=True)
class GestureCandidates:
    """Boolean snapshot of detected gesture intents for the current frame."""

    tracking_ok: bool = False
    two_hands_visible: bool = False
    wants_pause: bool = False
    wants_resume: bool = False
    wants_window_grab: bool = False
    wants_zoom: bool = False
    wants_drag: bool = False
    wants_scroll: bool = False
    wants_index_pinch: bool = False
    wants_middle_pinch: bool = False
    wants_pointer: bool = False


class ConflictResolver:
    """Arbitrates mutually exclusive gestures according to safety & ergonomics.

    Priority order:
      1. Tracking loss (safety first: release held buttons immediately).
      2. Pause / Resume holds.
      3. Active Drag lock (never accidentally interrupted by scroll/zoom).
      4. Two-handed Window Manipulation & Zoom (suppress single-hand clicks).
      5. Pinch pending (click/double-click/right-click).
      6. Scroll mode.
      7. Pointer active.
      8. Idle.
    """

    def resolve(self, current: GestureState, c: GestureCandidates) -> GestureState:
        if not c.tracking_ok:
            return GestureState.TRACKING_LOST

        if current == GestureState.PAUSED:
            return GestureState.IDLE if c.wants_resume else GestureState.PAUSED

        if c.wants_pause:
            return GestureState.PAUSED

        if current == GestureState.TRACKING_LOST:
            # Recover safely to IDLE first so clicks/drags require fresh intent.
            return GestureState.IDLE

        # Active dragging locks out scrolling, zoom, and window grab until pinch release.
        if current == GestureState.DRAGGING:
            return GestureState.DRAGGING if c.wants_drag else GestureState.IDLE

        # Two-handed modes take strict precedence over single-hand clicks and scrolling.
        if current == GestureState.WINDOW_MANIPULATION:
            return GestureState.WINDOW_MANIPULATION if c.wants_window_grab else GestureState.IDLE

        if current == GestureState.ZOOMING:
            return GestureState.ZOOMING if c.wants_zoom else GestureState.IDLE

        if c.two_hands_visible and c.wants_window_grab:
            return GestureState.WINDOW_MANIPULATION

        if c.two_hands_visible and c.wants_zoom:
            return GestureState.ZOOMING

        if current == GestureState.PINCH_PENDING:
            if c.wants_drag:
                return GestureState.DRAGGING
            if c.wants_index_pinch:
                return GestureState.PINCH_PENDING
            return GestureState.POINTER_ACTIVE if c.wants_pointer else GestureState.IDLE

        if c.wants_index_pinch:
            return GestureState.PINCH_PENDING

        if current == GestureState.SCROLLING:
            return GestureState.SCROLLING if c.wants_scroll else GestureState.IDLE

        if c.wants_scroll:
            return GestureState.SCROLLING

        if c.wants_pointer:
            return GestureState.POINTER_ACTIVE

        return GestureState.IDLE
