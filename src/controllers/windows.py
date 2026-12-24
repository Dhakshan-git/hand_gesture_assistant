"""Win32 window identification, move, resize, maximize, restore, and edge snapping."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Any

from ..diagnostics.logger import get_logger
from .display import DisplayController

log = get_logger("controllers.windows")

# Window classes that must never be moved or resized
_PROTECTED_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Progman",
    "WorkerW",
    "DV2ControlHost",
    "Windows.UI.Core.CoreWindow",
})


class WindowController:
    """Controls the desktop window under the cursor without touching normal interaction."""

    def __init__(
        self,
        display: DisplayController | None = None,
        simulation: bool = False,
        snap_edge_px: int = 28,
        min_width: int = 260,
        min_height: int = 180,
    ) -> None:
        self.display = display or DisplayController()
        self.simulation = bool(simulation)
        self.snap_edge_px = int(snap_edge_px)
        self.min_width = int(min_width)
        self.min_height = int(min_height)
        self._own_pid = os.getpid()

        self._lock = threading.Lock()
        self._grabbed_hwnd: int | None = None
        self._rect: list[float] | None = None  # [left, top, width, height]
        self._start_rect: list[float] | None = None
        self._maximized_by_gesture = False
        self._last_error = ""
        self.events: list[tuple[str, dict[str, Any]]] = []

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def is_grabbing(self) -> bool:
        with self._lock:
            return self._grabbed_hwnd is not None

    def _window_class(self, hwnd: int) -> str:
        from ._win32 import user32

        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, 256)
        return buf.value

    def _window_rect(self, hwnd: int) -> list[float] | None:
        from ._win32 import RECT, user32

        r = RECT()
        if user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return [float(r.left), float(r.top), float(r.right - r.left), float(r.bottom - r.top)]
        return None

    def _find_target_hwnd(self, x: int, y: int) -> int | None:
        if sys.platform != "win32":
            return None
        from ctypes import wintypes

        from ._win32 import GA_ROOT, POINT, user32

        hwnd = user32.WindowFromPoint(POINT(int(x), int(y)))
        if not hwnd:
            hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        root = int(user32.GetAncestor(hwnd, GA_ROOT) or hwnd)
        if not user32.IsWindow(root) or not user32.IsWindowVisible(root):
            return None
        cls_name = self._window_class(root)
        if cls_name in _PROTECTED_CLASSES:
            return None

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(root, ctypes.byref(pid))
        if pid.value == self._own_pid:
            # Never grab or resize AETHER's own dashboard, dialogs, or overlay.
            return None

        return root

    def _clamp_rect_to_work_area(self, rect: list[float]) -> list[float]:
        left, top, width, height = rect
        cx = int(left + width * 0.5)
        cy = int(top + height * 0.5)
        wl, wt, wr, wb = self.display.work_area_for_point(cx, cy)
        ww = max(self.min_width, wr - wl)
        wh = max(self.min_height, wb - wt)
        width = max(float(self.min_width), min(float(ww), width))
        height = max(float(self.min_height), min(float(wh), height))
        # Ensure at least the title bar and a horizontal strip stay reachable on-screen.
        visible_margin = min(80.0, width * 0.25)
        left = max(float(wl) - width + visible_margin, min(float(wr) - visible_margin, left))
        top = max(float(wt), min(float(wb) - 48.0, top))
        return [left, top, width, height]

    def grab_at(self, x: int, y: int) -> bool:
        with self._lock:
            if self.simulation:
                self._grabbed_hwnd = 999999
                self._rect = [200.0, 150.0, 960.0, 640.0]
                self._start_rect = list(self._rect)
                self._maximized_by_gesture = False
                self._last_error = ""
                self.events.append(("grab_start", {"x": x, "y": y}))
                log.info("[SIM] window grab_start at (%d, %d)", x, y)
                return True

            hwnd = self._find_target_hwnd(x, y)
            if hwnd is None:
                self._last_error = "No movable window under cursor."
                return False
            rect = self._window_rect(hwnd)
            if rect is None:
                self._last_error = "Could not query window rectangle."
                return False

            self._grabbed_hwnd = hwnd
            self._rect = rect
            self._start_rect = list(rect)
            self._maximized_by_gesture = False
            self._last_error = ""
            log.info("Grabbed window hwnd=%s rect=%s", hwnd, [round(v) for v in rect])
            return True

    def transform(
        self,
        dx_norm: float,
        dy_norm: float,
        dspan_ratio: float,
        command: str | None = None,
    ) -> None:
        with self._lock:
            if self._grabbed_hwnd is None or self._rect is None:
                return

            if not self.simulation and sys.platform == "win32":
                from ._win32 import user32

                if not user32.IsWindow(self._grabbed_hwnd):
                    self._grabbed_hwnd = None
                    self._rect = None
                    self._start_rect = None
                    self._maximized_by_gesture = False
                    self._last_error = "Grabbed window was closed."
                    return

            if command in ("maximize", "restore"):
                self._apply_show_command_locked(command)
                return

            # Keep a gesture-maximized window maximized for the rest of this grab
            # instead of immediately calling SW_RESTORE on the next frame.
            if self._maximized_by_gesture:
                return

            cx = int(self._rect[0] + self._rect[2] * 0.5)
            cy = int(self._rect[1] + self._rect[3] * 0.5)
            mon = self.display.monitor_containing(cx, cy)

            dx_px = dx_norm * mon.width
            dy_px = dy_norm * mon.height

            left, top, width, height = self._rect
            # Resize smoothly around window center when hands spread apart or move closer
            if abs(dspan_ratio) > 0.004:
                scale = max(0.75, min(1.35, 1.0 + dspan_ratio))
                new_w = max(self.min_width, min(mon.width, width * scale))
                new_h = max(self.min_height, min(mon.height, height * scale))
                left -= (new_w - width) * 0.5
                top -= (new_h - height) * 0.5
                width, height = new_w, new_h

            left += dx_px
            top += dy_px
            self._rect = [left, top, width, height]

            if self.simulation:
                self.events.append(("transform", {
                    "left": round(left), "top": round(top),
                    "width": round(width), "height": round(height),
                }))
                return

            if sys.platform != "win32":
                return

            from ._win32 import SW_RESTORE, SWP_NOACTIVATE, SWP_NOZORDER, user32

            if user32.IsZoomed(self._grabbed_hwnd):
                user32.ShowWindow(self._grabbed_hwnd, SW_RESTORE)
            ok = user32.SetWindowPos(
                self._grabbed_hwnd,
                0,
                int(round(left)),
                int(round(top)),
                int(round(width)),
                int(round(height)),
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
            if not ok:
                self._last_error = "Window refused move/resize (may be elevated or fixed-size)."

    def _apply_show_command_locked(self, command: str) -> None:
        if self._grabbed_hwnd is None:
            return
        if command == "maximize":
            self._maximized_by_gesture = True
        elif command == "restore":
            self._maximized_by_gesture = False

        if self.simulation:
            self.events.append((command, {"hwnd": self._grabbed_hwnd}))
            log.info("[SIM] window %s", command)
            return
        if sys.platform != "win32":
            return

        from ._win32 import SW_MAXIMIZE, SW_RESTORE, user32

        flag = SW_MAXIMIZE if command == "maximize" else SW_RESTORE
        user32.ShowWindow(self._grabbed_hwnd, flag)
        updated = self._window_rect(self._grabbed_hwnd)
        if updated is not None:
            self._rect = updated

    def release(self) -> None:
        """Finish window grab, keep window on-screen, and apply optional edge snapping."""
        with self._lock:
            if self._grabbed_hwnd is None:
                return
            hwnd = self._grabbed_hwnd
            rect = self._rect
            start_rect = self._start_rect
            maximized_by_gesture = self._maximized_by_gesture
            self._grabbed_hwnd = None
            self._rect = None
            self._start_rect = None
            self._maximized_by_gesture = False

            if rect is None:
                return

            if not self.simulation and sys.platform == "win32":
                from ._win32 import user32

                if not user32.IsWindow(hwnd):
                    return

            if maximized_by_gesture:
                if self.simulation:
                    self.events.append(("grab_end", {"hwnd": hwnd}))
                return

            moved_px = 0.0
            if start_rect is not None:
                moved_px = max(abs(rect[i] - start_rect[i]) for i in range(4))

            left, top, width, height = self._clamp_rect_to_work_area(rect)
            cx = int(left + width * 0.5)
            cy = int(top + height * 0.5)
            wl, wt, wr, wb = self.display.work_area_for_point(cx, cy)
            ww = wr - wl
            wh = wb - wt

            snap_rect: tuple[int, int, int, int] | None = None
            if moved_px >= 16.0:
                if abs(top - wt) <= self.snap_edge_px:
                    snap_rect = (wl, wt, ww, wh)  # Snap top = maximize to work area
                elif abs(left - wl) <= self.snap_edge_px:
                    snap_rect = (wl, wt, ww // 2, wh)  # Snap left half
                elif abs((left + width) - wr) <= self.snap_edge_px:
                    snap_rect = (wl + ww // 2, wt, ww // 2, wh)  # Snap right half

            final_rect = snap_rect if snap_rect is not None else (
                (int(round(left)), int(round(top)), int(round(width)), int(round(height)))
                if [left, top, width, height] != rect
                else None
            )

            if final_rect is not None:
                if self.simulation:
                    evt = "snap" if snap_rect is not None else "clamp"
                    self.events.append((evt, {"rect": final_rect}))
                    log.info("[SIM] window %s to %s", evt, final_rect)
                elif sys.platform == "win32":
                    from ._win32 import SWP_NOACTIVATE, SWP_NOZORDER, user32

                    sl, st, sw, sh = final_rect
                    user32.SetWindowPos(hwnd, 0, sl, st, sw, sh, SWP_NOZORDER | SWP_NOACTIVATE)
            elif self.simulation:
                self.events.append(("grab_end", {"hwnd": hwnd}))
