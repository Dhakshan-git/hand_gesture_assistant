"""Camera-to-screen coordinate mapping, multi-monitor support, DPI awareness,
dead zones, precision mode, and pinch anchor stabilization.
"""

from __future__ import annotations

import collections
import ctypes
import math
import sys
from dataclasses import dataclass
from typing import Sequence

from .one_euro_filter import OneEuroFilter2D


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """Physical pixel rectangle of a monitor in Windows virtual desktop coordinates."""

    index: int
    name: str
    left: int
    top: int
    width: int
    height: int
    is_primary: bool
    dpi_scale: float = 1.0

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(slots=True)
class ActiveRegion:
    """Normalized camera-space rectangle mapped to the target screen area."""

    x_min: float = 0.14
    y_min: float = 0.14
    x_max: float = 0.86
    y_max: float = 0.86

    def width(self) -> float:
        return max(0.05, self.x_max - self.x_min)

    def height(self) -> float:
        return max(0.05, self.y_max - self.y_min)

    def clamped(self) -> "ActiveRegion":
        xmin = max(0.0, min(0.9, self.x_min))
        ymin = max(0.0, min(0.9, self.y_min))
        xmax = max(xmin + 0.05, min(1.0, self.x_max))
        ymax = max(ymin + 0.05, min(1.0, self.y_max))
        return ActiveRegion(xmin, ymin, xmax, ymax)


@dataclass(slots=True)
class CursorSample:
    """Timestamped cursor position stored for pre-pinch anchor stabilization."""

    timestamp: float
    x: float
    y: float
    speed: float = 0.0


def enable_dpi_awareness() -> None:
    """Enable Windows Per-Monitor v2 DPI awareness so coordinates match real pixels."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def get_monitors() -> list[MonitorInfo]:
    """Enumerate attached monitors using Win32 APIs with a safe fallback."""
    if sys.platform != "win32":
        return [MonitorInfo(0, "Primary", 0, 0, 1920, 1080, True, 1.0)]

    from ctypes import wintypes

    from ..controllers._win32 import MONITORINFOEXW, MONITORINFOF_PRIMARY, RECT, user32

    monitors: list[MonitorInfo] = []
    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(RECT),
        wintypes.LPARAM,
    )

    def _callback(hmonitor, hdc, lprect, lparam):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            r = info.rcMonitor
            dpi_scale = 1.0
            try:
                dpix = wintypes.UINT(96)
                dpiy = wintypes.UINT(96)
                shcore = ctypes.WinDLL("shcore")
                shcore.GetDpiForMonitor.argtypes = [
                    wintypes.HMONITOR,
                    ctypes.c_int,
                    ctypes.POINTER(wintypes.UINT),
                    ctypes.POINTER(wintypes.UINT),
                ]
                shcore.GetDpiForMonitor.restype = ctypes.c_long
                if shcore.GetDpiForMonitor(
                    hmonitor, 0, ctypes.byref(dpix), ctypes.byref(dpiy)
                ) == 0:
                    dpi_scale = dpix.value / 96.0
            except Exception:
                pass
            idx = len(monitors)
            monitors.append(
                MonitorInfo(
                    index=idx,
                    name=info.szDevice or f"Display {idx + 1}",
                    left=int(r.left),
                    top=int(r.top),
                    width=int(r.right - r.left),
                    height=int(r.bottom - r.top),
                    is_primary=bool(info.dwFlags & MONITORINFOF_PRIMARY),
                    dpi_scale=round(dpi_scale, 3),
                )
            )
        return True

    try:
        user32.EnumDisplayMonitors.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(RECT),
            MonitorEnumProc,
            wintypes.LPARAM,
        ]
        user32.EnumDisplayMonitors.restype = wintypes.BOOL
        user32.EnumDisplayMonitors(None, None, MonitorEnumProc(_callback), 0)
    except Exception:
        pass

    if not monitors:
        w = int(user32.GetSystemMetrics(0)) or 1920
        h = int(user32.GetSystemMetrics(1)) or 1080
        monitors.append(MonitorInfo(0, "Primary", 0, 0, w, h, True, 1.0))

    return monitors


def compute_virtual_bounds(monitors: Sequence[MonitorInfo]) -> MonitorInfo:
    """Return a bounding MonitorInfo covering all monitors."""
    left = min(m.left for m in monitors)
    top = min(m.top for m in monitors)
    right = max(m.right for m in monitors)
    bottom = max(m.bottom for m in monitors)
    return MonitorInfo(
        index=-1,
        name="Virtual Desktop",
        left=left,
        top=top,
        width=right - left,
        height=bottom - top,
        is_primary=True,
        dpi_scale=1.0,
    )


class PinchAnchorStabilizer:
    """Prevents cursor jump when index finger moves toward the thumb during pinch.

    Maintains a short ring buffer of recent cursor samples. When a pinch starts,
    it selects the most stable pre-pinch coordinate (lowest velocity / pre-onset
    window) and locks the cursor near that anchor during ``freeze_s``.
    """

    def __init__(self, history_s: float = 0.14, freeze_s: float = 0.11) -> None:
        self.history_s = max(0.04, float(history_s))
        self.freeze_s = max(0.0, float(freeze_s))
        self._history: collections.deque[CursorSample] = collections.deque(maxlen=60)
        self._anchor: tuple[float, float] | None = None
        self._freeze_until: float = 0.0

    def reset(self) -> None:
        self._history.clear()
        self._anchor = None
        self._freeze_until = 0.0

    def record(self, x: float, y: float, speed: float, timestamp: float) -> None:
        self._history.append(CursorSample(timestamp=timestamp, x=x, y=y, speed=speed))
        cutoff = timestamp - self.history_s * 1.5
        while self._history and self._history[0].timestamp < cutoff:
            self._history.popleft()

    def lock_anchor(self, fallback_x: float, fallback_y: float, timestamp: float) -> tuple[float, float]:
        """Choose the best stable cursor position from recent pre-pinch history."""
        cutoff_old = timestamp - self.history_s
        cutoff_new = timestamp - 0.035  # skip the final 35ms of pinch-onset lunge
        candidates = [s for s in self._history if cutoff_old <= s.timestamp <= cutoff_new]
        if not candidates:
            candidates = list(self._history)
        if candidates:
            # Prefer calm samples before the index finger lunged toward the thumb.
            best = min(candidates, key=lambda s: s.speed)
            self._anchor = (best.x, best.y)
        else:
            self._anchor = (fallback_x, fallback_y)
        self._freeze_until = timestamp + self.freeze_s
        return self._anchor

    def release(self) -> None:
        self._anchor = None
        self._freeze_until = 0.0

    def is_frozen(self, timestamp: float) -> bool:
        return self._anchor is not None and timestamp < self._freeze_until

    @property
    def anchor(self) -> tuple[float, float] | None:
        return self._anchor


class CoordinateMapper:
    """Maps normalized hand coordinates (0..1) to smoothed OS pixel coordinates."""

    def __init__(
        self,
        monitors: Sequence[MonitorInfo] | None = None,
        monitor_mode: str = "primary",
        monitor_index: int = 0,
        active_region: ActiveRegion | None = None,
        mirror: bool = True,
        mode: str = "absolute",
        sensitivity: float = 1.0,
        relative_gain: float = 1.8,
        acceleration: float = 0.25,
        dead_zone_px: float = 1.6,
        precision_mode_speed_px_s: float = 90.0,
        precision_mode_gain: float = 0.55,
        edge_overscan: float = 0.03,
        min_cutoff: float = 1.1,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
        pinch_anchor_history_s: float = 0.14,
        pinch_freeze_s: float = 0.11,
    ) -> None:
        self.monitors = list(monitors) if monitors is not None else get_monitors()
        self.monitor_mode = monitor_mode
        self.monitor_index = monitor_index
        self.active_region = (active_region or ActiveRegion()).clamped()
        self.mirror = bool(mirror)
        self.mode = mode  # "absolute" or "relative"
        self.sensitivity = float(sensitivity)
        self.relative_gain = float(relative_gain)
        self.acceleration = float(acceleration)
        self.dead_zone_px = float(dead_zone_px)
        self.precision_mode_speed_px_s = float(precision_mode_speed_px_s)
        self.precision_mode_gain = float(precision_mode_gain)
        self.edge_overscan = float(edge_overscan)

        self.filter = OneEuroFilter2D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.anchor_stabilizer = PinchAnchorStabilizer(
            history_s=pinch_anchor_history_s,
            freeze_s=pinch_freeze_s,
        )
        self._last_output: tuple[float, float] | None = None
        self._relative_pos: tuple[float, float] | None = None
        self._last_raw_norm: tuple[float, float] | None = None
        self._last_timestamp: float | None = None

    @property
    def target_bounds(self) -> MonitorInfo:
        if not self.monitors:
            return MonitorInfo(0, "Fallback", 0, 0, 1920, 1080, True, 1.0)
        if self.monitor_mode == "all":
            return compute_virtual_bounds(self.monitors)
        if self.monitor_mode == "index" and 0 <= self.monitor_index < len(self.monitors):
            return self.monitors[self.monitor_index]
        for m in self.monitors:
            if m.is_primary:
                return m
        return self.monitors[0]

    def reset(self) -> None:
        self.filter.reset()
        self.anchor_stabilizer.reset()
        self._last_output = None
        self._relative_pos = None
        self._last_raw_norm = None
        self._last_timestamp = None

    def set_monitors(self, monitors: Sequence[MonitorInfo]) -> None:
        self.monitors = list(monitors)

    def _clamp_to_screen(self, x: float, y: float) -> tuple[float, float]:
        b = self.target_bounds
        cx = max(float(b.left), min(float(b.right - 1), x))
        cy = max(float(b.top), min(float(b.bottom - 1), y))
        return cx, cy

    def _map_absolute_raw(self, nx: float, ny: float) -> tuple[float, float]:
        # Note: camera frames passed after mirror flip already have x mirrored.
        # Only invert here when caller sends raw unflipped coordinates with mirror=True.
        r = self.active_region
        overscan = self.edge_overscan
        u = (nx - r.x_min) / r.width()
        v = (ny - r.y_min) / r.height()

        # Apply center-relative sensitivity scaling in active space
        u = 0.5 + (u - 0.5) * self.sensitivity
        v = 0.5 + (v - 0.5) * self.sensitivity

        # Allow edge overscan so users easily reach corners (0 and width-1)
        u = (u + overscan) / (1.0 + 2.0 * overscan) if overscan > 0 else u
        v = (v + overscan) / (1.0 + 2.0 * overscan) if overscan > 0 else v

        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))

        b = self.target_bounds
        x = b.left + u * max(1, b.width - 1)
        y = b.top + v * max(1, b.height - 1)
        return x, y

    def map_point(
        self,
        norm_x: float,
        norm_y: float,
        timestamp: float,
        apply_mirror: bool = False,
        record_history: bool = True,
        dragging: bool = False,
    ) -> tuple[int, int]:
        """Map normalized fingertip coordinates to smoothed screen pixel coordinates."""
        nx = (1.0 - norm_x) if (apply_mirror and self.mirror) else norm_x
        ny = norm_y
        b = self.target_bounds

        # Stronger adaptive anti-shake smoothing & dead zone while dragging.
        eff_min_cutoff = (self.filter.min_cutoff * 0.45) if dragging else None
        eff_beta = (self.filter.beta * 0.60) if dragging else None
        eff_dead_zone = max(self.dead_zone_px, 4.0) if dragging else self.dead_zone_px
        eff_prec_gain = min(self.precision_mode_gain, 0.40) if dragging else self.precision_mode_gain

        # If pinch anchor stabilizer is actively frozen, keep cursor glued to target.
        if self.anchor_stabilizer.is_frozen(timestamp) and self.anchor_stabilizer.anchor is not None:
            ax, ay = self.anchor_stabilizer.anchor
            self._last_output = (ax, ay)
            if self.mode == "relative":
                # Keep raw baseline current so unfreezing does not jump across the frozen delta.
                self._relative_pos = (ax, ay)
                self._last_raw_norm = (nx, ny)
                self._last_timestamp = timestamp
            return int(round(ax)), int(round(ay))

        if self.mode == "relative":
            if self._relative_pos is None or self._last_raw_norm is None or self._last_timestamp is None:
                rx, ry = self._map_absolute_raw(nx, ny)
                self._relative_pos = (rx, ry)
                self._last_raw_norm = (nx, ny)
                self._last_output = (rx, ry)
                self._last_timestamp = timestamp
                self.filter.reset()
                fx, fy = self.filter.filter(rx, ry, timestamp)
                if record_history:
                    self.anchor_stabilizer.record(fx, fy, 0.0, timestamp)
                return int(round(fx)), int(round(fy))

            dt = max(1e-4, min(0.25, timestamp - self._last_timestamp))
            dx_norm = nx - self._last_raw_norm[0]
            dy_norm = ny - self._last_raw_norm[1]
            self._last_raw_norm = (nx, ny)
            self._last_timestamp = timestamp

            # Scale normalized delta to pixels with velocity-based acceleration
            dx_px = dx_norm * b.width * self.relative_gain * self.sensitivity
            dy_px = dy_norm * b.height * self.relative_gain * self.sensitivity
            dist_px = math.hypot(dx_px, dy_px)
            speed_px_s = dist_px / dt

            if speed_px_s < self.precision_mode_speed_px_s:
                gain = self.precision_mode_gain
            else:
                norm_speed = (speed_px_s - self.precision_mode_speed_px_s) / 900.0
                gain = 1.0 + self.acceleration * min(2.0, norm_speed)

            # Integrate onto the unfiltered virtual cursor so smoothing and dead-zone
            # never discard slow hand movement over time.
            target_x, target_y = self._clamp_to_screen(
                self._relative_pos[0] + dx_px * gain,
                self._relative_pos[1] + dy_px * gain,
            )
            self._relative_pos = (target_x, target_y)
            fx, fy = self.filter.filter(
                target_x,
                target_y,
                timestamp,
                min_cutoff_override=eff_min_cutoff,
                beta_override=eff_beta,
            )
        else:
            raw_x, raw_y = self._map_absolute_raw(nx, ny)
            fx, fy = self.filter.filter(
                raw_x,
                raw_y,
                timestamp,
                min_cutoff_override=eff_min_cutoff,
                beta_override=eff_beta,
            )
            self._last_raw_norm = (nx, ny)
            self._last_timestamp = timestamp

        fx, fy = self._clamp_to_screen(fx, fy)

        # Dead zone suppresses micro-tremors before precision damping so slow moves aren't trapped.
        if self._last_output is not None:
            step = math.hypot(fx - self._last_output[0], fy - self._last_output[1])
            if step < eff_dead_zone:
                fx, fy = self._last_output
            elif self.mode != "relative" and self.filter.speed < self.precision_mode_speed_px_s and step < (18.0 if dragging else 12.0):
                fx = self._last_output[0] + (fx - self._last_output[0]) * eff_prec_gain
                fy = self._last_output[1] + (fy - self._last_output[1]) * eff_prec_gain

        self._last_output = (fx, fy)
        if record_history:
            self.anchor_stabilizer.record(fx, fy, self.filter.speed, timestamp)

        return int(round(fx)), int(round(fy))

    @property
    def last_position(self) -> tuple[int, int] | None:
        if self._last_output is None:
            return None
        return int(round(self._last_output[0])), int(round(self._last_output[1]))

    def lock_pinch_anchor(self, timestamp: float) -> tuple[int, int] | None:
        if self._last_output is None:
            return None
        ax, ay = self.anchor_stabilizer.lock_anchor(
            self._last_output[0], self._last_output[1], timestamp
        )
        self._last_output = (ax, ay)
        if self.mode == "relative":
            self._relative_pos = (ax, ay)
        self.filter.set_position(ax, ay, timestamp)
        return int(round(ax)), int(round(ay))

    def release_pinch_anchor(self) -> None:
        self.anchor_stabilizer.release()

    def screen_to_norm_estimate(self, px: float, py: float) -> tuple[float, float]:
        b = self.target_bounds
        return (
            (px - b.left) / max(1, b.width - 1),
            (py - b.top) / max(1, b.height - 1),
        )
