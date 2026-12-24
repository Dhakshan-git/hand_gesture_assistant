"""Drag-and-drop initiation and tracking helper."""

from __future__ import annotations

import math
from typing import Any


class DragController:
    """Determines when a held thumb-index pinch transitions from click-pending to drag."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.drag_hold_s = float(cfg.get("drag_hold_s", 0.26))
        self.drag_move_threshold_ratio = float(cfg.get("drag_move_threshold_ratio", 0.18))
        self._start_pos: tuple[float, float] | None = None
        self._start_time: float | None = None
        self._active = False

    def update_config(self, config: dict[str, Any]) -> None:
        self.drag_hold_s = float(config.get("drag_hold_s", self.drag_hold_s))
        self.drag_move_threshold_ratio = float(
            config.get("drag_move_threshold_ratio", self.drag_move_threshold_ratio)
        )

    def reset(self) -> None:
        self._start_pos = None
        self._start_time = None
        self._active = False

    def begin_pending(self, norm_pos: tuple[float, float], timestamp: float) -> None:
        self._start_pos = norm_pos
        self._start_time = timestamp
        self._active = False

    def should_start_drag(
        self,
        norm_pos: tuple[float, float],
        hand_scale: float,
        timestamp: float,
    ) -> bool:
        if self._active:
            return True
        if self._start_time is None or self._start_pos is None:
            return False
        held_s = timestamp - self._start_time
        moved = math.hypot(norm_pos[0] - self._start_pos[0], norm_pos[1] - self._start_pos[1])
        move_thr = max(0.025, hand_scale * self.drag_move_threshold_ratio)
        # Either sustained hold OR deliberate drag movement after a clear pinch pause starts dragging.
        if held_s >= self.drag_hold_s or (held_s >= 0.20 and moved >= move_thr):
            self._active = True
            return True
        return False

    @property
    def is_dragging(self) -> bool:
        return self._active
