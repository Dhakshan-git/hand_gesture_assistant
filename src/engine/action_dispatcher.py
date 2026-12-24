"""Translates GestureAction intents into OS controller calls (or simulation logs)."""

from __future__ import annotations

import threading
from typing import Any, Sequence

from ..controllers.keyboard import KeyboardController
from ..controllers.mouse import MouseController
from ..controllers.windows import WindowController
from ..controllers.zoom import ZoomController
from ..diagnostics.logger import get_logger
from ..gestures.gesture_state import ActionType, GestureAction
from ..mathematics.coordinate_mapping import CoordinateMapper

log = get_logger("engine.dispatcher")


class ActionDispatcher:
    """Executes gesture actions independently of UI rendering."""

    def __init__(
        self,
        mapper: CoordinateMapper,
        mouse: MouseController,
        keyboard: KeyboardController,
        windows: WindowController,
        zoom: ZoomController,
        control_enabled: bool = False,
        simulation_mode: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.mapper = mapper
        self.mouse = mouse
        self.keyboard = keyboard
        self.windows = windows
        self.zoom = zoom
        self.control_enabled = bool(control_enabled)
        self.simulation_mode = bool(simulation_mode)
        self.last_cursor_px: tuple[int, int] | None = None
        self.last_action_name: str = ""
        self.recent_events: list[dict[str, Any]] = []

    def set_control_enabled(self, enabled: bool) -> None:
        with self._lock:
            enabled = bool(enabled)
            if not enabled and self.control_enabled:
                self.release_all()
            self.control_enabled = enabled

    def release_all(self) -> None:
        """Unconditionally release any held buttons, keys, or grabbed windows."""
        with self._lock:
            self.mapper.release_pinch_anchor()
            self.mouse.release_all()
            self.keyboard.release_all()
            if self.windows.is_grabbing:
                self.windows.release()

    def _record(self, action_type: ActionType, payload: dict[str, Any]) -> None:
        if action_type == ActionType.MOVE_CURSOR:
            return
        self.last_action_name = action_type.value
        self.recent_events.append({"action": action_type.value, "payload": payload})
        if len(self.recent_events) > 50:
            self.recent_events = self.recent_events[-50:]

    def dispatch(self, actions: Sequence[GestureAction]) -> tuple[int, int] | None:
        """Process ordered actions for one frame; returns current mapped cursor pixels."""
        with self._lock:
            for action in actions:
                at = action.action_type
                p = action.payload
                self._record(at, p)

                if at == ActionType.LOCK_ANCHOR:
                    pos = self.mapper.lock_pinch_anchor(action.timestamp)
                    if pos is not None:
                        self.last_cursor_px = pos
                        if self.control_enabled:
                            self.mouse.move_to(pos[0], pos[1])
                    continue

                if at == ActionType.RELEASE_ANCHOR:
                    self.mapper.release_pinch_anchor()
                    continue

                if at == ActionType.RELEASE_ALL:
                    self.release_all()
                    continue

                if at == ActionType.MOVE_CURSOR:
                    norm = p.get("norm")
                    if norm is not None:
                        px, py = self.mapper.map_point(
                            float(norm[0]),
                            float(norm[1]),
                            action.timestamp,
                            apply_mirror=False,  # Camera frame is already flipped when mirror=True
                            dragging=bool(p.get("dragging", False)),
                        )
                        self.last_cursor_px = (px, py)
                        if self.control_enabled:
                            self.mouse.move_to(px, py)
                    continue

                if not self.control_enabled:
                    continue

                if at == ActionType.MOUSE_DOWN:
                    self.mouse.left_down()
                elif at == ActionType.MOUSE_UP:
                    self.mouse.left_up()
                elif at == ActionType.LEFT_CLICK:
                    self.mouse.left_click()
                elif at == ActionType.DOUBLE_CLICK:
                    self.mouse.double_click()
                elif at == ActionType.RIGHT_CLICK:
                    self.mouse.right_click()
                elif at == ActionType.SCROLL:
                    self.mouse.scroll(int(p.get("dx", 0)), int(p.get("dy", 0)))
                elif at == ActionType.ZOOM:
                    self.zoom.zoom(int(p.get("steps", 0)))
                elif at == ActionType.WINDOW_GRAB_START:
                    pos = self.last_cursor_px or self.mouse.get_position()
                    self.windows.grab_at(pos[0], pos[1])
                elif at == ActionType.WINDOW_TRANSFORM:
                    self.windows.transform(
                        float(p.get("dx_norm", 0.0)),
                        float(p.get("dy_norm", 0.0)),
                        float(p.get("dspan_ratio", 0.0)),
                        command=p.get("command"),
                    )
                elif at == ActionType.WINDOW_GRAB_END:
                    self.windows.release()

            return self.last_cursor_px
