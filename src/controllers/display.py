"""Display geometry, DPI awareness, and work-area helpers."""

from __future__ import annotations

import ctypes
import sys

from ..mathematics.coordinate_mapping import (
    MonitorInfo,
    compute_virtual_bounds,
    enable_dpi_awareness,
    get_monitors,
)


class DisplayController:
    """Provides monitor enumeration, virtual desktop bounds, and work-area rectangles."""

    def __init__(self) -> None:
        enable_dpi_awareness()
        self._monitors: list[MonitorInfo] = get_monitors()

    def refresh(self) -> list[MonitorInfo]:
        self._monitors = get_monitors()
        return list(self._monitors)

    @property
    def monitors(self) -> list[MonitorInfo]:
        return list(self._monitors)

    @property
    def virtual_bounds(self) -> MonitorInfo:
        return compute_virtual_bounds(self._monitors)

    def monitor_containing(self, x: int, y: int) -> MonitorInfo:
        for m in self._monitors:
            if m.left <= x < m.right and m.top <= y < m.bottom:
                return m
        return self._monitors[0] if self._monitors else MonitorInfo(0, "Primary", 0, 0, 1920, 1080, True, 1.0)

    def work_area_for_point(self, x: int, y: int) -> tuple[int, int, int, int]:
        """Return ``(left, top, right, bottom)`` excluding taskbar for the monitor at ``(x, y)``."""
        if sys.platform != "win32":
            m = self.monitor_containing(x, y)
            return (m.left, m.top, m.right, m.bottom)

        from ctypes import wintypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", wintypes.LONG),
                ("top", wintypes.LONG),
                ("right", wintypes.LONG),
                ("bottom", wintypes.LONG),
            ]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", RECT),
                ("rcWork", RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        try:
            pt = POINT(int(x), int(y))
            hm = ctypes.windll.user32.MonitorFromPoint(pt, 2)  # MONITOR_DEFAULTTONEAREST
            if hm:
                mi = MONITORINFO()
                mi.cbSize = ctypes.sizeof(MONITORINFO)
                if ctypes.windll.user32.GetMonitorInfoW(hm, ctypes.byref(mi)):
                    r = mi.rcWork
                    return (int(r.left), int(r.top), int(r.right), int(r.bottom))
        except Exception:
            pass

        m = self.monitor_containing(x, y)
        return (m.left, m.top, m.right, m.bottom)
