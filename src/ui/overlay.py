"""Lightweight, click-through desktop reticle overlay (compact window for maximum FPS).

Instead of repainting a full-virtual-desktop 1920x1200+ translucent window 30 times
per second (which starves DWM and drops MediaPipe CPU inference down to ~10 FPS),
this uses a tiny floating reticle window (~200x76 px) and an on-demand warning toast.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from ..gestures.gesture_state import GestureState
from ..mathematics.coordinate_mapping import MonitorInfo

if sys.platform == "win32":
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_LAYERED = 0x00080000
    WS_EX_NOACTIVATE = 0x08000000
    WS_EX_TOOLWINDOW = 0x00000080


def _apply_clickthrough(widget: QWidget) -> None:
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        u32 = ctypes.windll.user32
        style = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        u32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    except Exception:
        pass


def _overlay_flags() -> Qt.WindowType:
    return (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
        | Qt.WindowType.WindowTransparentForInput
        | Qt.WindowType.WindowDoesNotAcceptFocus
    )


class _WarningToast(QWidget):
    """Small top-center banner shown only when tracking loss or quality warning occurs."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowTitle("AETHER Overlay Notice")
        self.setWindowFlags(_overlay_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._text = ""
        self.resize(360, 36)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_clickthrough(self)

    def set_message(self, text: str) -> None:
        if not text:
            if self.isVisible():
                self.hide()
            self._text = ""
            return
        if text == self._text and self.isVisible():
            return
        self._text = text
        w = max(240, min(440, len(text) * 8 + 48))
        self.resize(w, 34)
        app = QApplication.instance()
        if app is not None and app.primaryScreen() is not None:
            geo = app.primaryScreen().geometry()
            self.move(int(geo.x() + (geo.width() - w) * 0.5), int(geo.y() + 18))
        self.show()
        self.update()

    def paintEvent(self, event) -> None:
        if not self._text:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(23, 23, 26, 232))
        painter.setPen(QPen(QColor("#F59E0B"), 1.0))
        painter.drawRoundedRect(QRectF(1, 1, self.width() - 2, self.height() - 2), 8, 8)
        painter.setPen(QColor("#FDE68A"))
        painter.setFont(QFont("Inter", 9, QFont.Weight.Medium))
        painter.drawText(QRectF(0, 0, self.width(), self.height()), Qt.AlignmentFlag.AlignCenter, f"•  {self._text}")


class CursorOverlay(QWidget):
    """Tiny click-through cursor reticle window (128x fewer pixels than full-screen overlay)."""

    _RETICLE_ORIGIN_X = 36
    _RETICLE_ORIGIN_Y = 38
    _WIN_W = 190
    _WIN_H = 76

    def __init__(self, monitors: Sequence[MonitorInfo] | None = None) -> None:
        super().__init__(None)
        self.setWindowTitle("AETHER Overlay")
        self.setWindowFlags(_overlay_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.resize(self._WIN_W, self._WIN_H)

        self._monitors: list[MonitorInfo] = list(monitors) if monitors else []
        self._cursor_pos: tuple[int, int] | None = None
        self._state: GestureState = GestureState.IDLE
        self._gesture_label: str = ""
        self._control_enabled: bool = False
        self._pinch_ratio: float | None = None
        self._mouse_held: bool = False
        self._warning: str = ""
        self._pulse: float = 0.0
        self._hover_remaining_s: float = 0.0
        self._hover_total_s: float = 2.0
        self._hover_target_name: str = ""
        self._hover_intent_progress: float = 0.0
        self._last_paint_key: tuple | None = None
        self._last_win_pos: tuple[int, int] | None = None
        self._toast = _WarningToast()

    def set_monitors(self, monitors: Sequence[MonitorInfo]) -> None:
        self._monitors = list(monitors)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _apply_clickthrough(self)

    def hideEvent(self, event) -> None:
        self._toast.hide()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._toast.close()
        super().closeEvent(event)

    def _physical_to_logical_global(self, px: int, py: int) -> tuple[int, int]:
        """Convert physical virtual-desktop pixel coordinates to Qt6 logical global coords."""
        app = QApplication.instance()
        screens = app.screens() if app is not None else []
        if self._monitors and len(self._monitors) == len(screens):
            for mon, scr in zip(self._monitors, screens):
                if mon.left <= px < mon.right and mon.top <= py < mon.bottom:
                    g = scr.geometry()
                    u = (px - mon.left) / max(1, mon.width)
                    v = (py - mon.top) / max(1, mon.height)
                    pt = QPointF(g.x() + u * g.width(), g.y() + v * g.height()).toPoint()
                    return int(pt.x()), int(pt.y())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return int(round(px / dpr)), int(round(py / dpr))

    def update_telemetry(
        self,
        cursor_px: tuple[int, int] | None,
        state: GestureState,
        gesture_label: str,
        control_enabled: bool,
        pinch_ratio: float | None = None,
        mouse_held: bool = False,
        warning: str = "",
        hover_remaining_s: float = 0.0,
        hover_total_s: float = 2.0,
        hover_target_name: str = "",
        hover_intent_progress: float = 0.0,
    ) -> None:
        self._cursor_pos = cursor_px
        self._state = state
        self._gesture_label = gesture_label
        self._control_enabled = control_enabled
        self._pinch_ratio = pinch_ratio
        self._mouse_held = mouse_held
        self._warning = warning
        self._hover_remaining_s = max(0.0, float(hover_remaining_s))
        self._hover_total_s = max(0.3, float(hover_total_s))
        self._hover_target_name = hover_target_name
        self._hover_intent_progress = max(0.0, min(1.0, float(hover_intent_progress)))

        warn_msg = ""
        if control_enabled and (warning or state == GestureState.TRACKING_LOST):
            warn_msg = warning or "Tracking Lost — Controls Frozen"
        elif warning:
            warn_msg = warning
        self._toast.set_message(warn_msg)

        if not control_enabled or cursor_px is None or state == GestureState.PAUSED:
            if self.isVisible():
                self.hide()
            return

        if state == GestureState.ZOOMING:
            self._pulse = (self._pulse + 0.08) % 1.0

        lx, ly = self._physical_to_logical_global(int(cursor_px[0]), int(cursor_px[1]))
        win_pos = (lx - self._RETICLE_ORIGIN_X, ly - self._RETICLE_ORIGIN_Y)
        if win_pos != self._last_win_pos:
            self._last_win_pos = win_pos
            self.move(win_pos[0], win_pos[1])
        if not self.isVisible():
            self.show()

        # Only repaint when visual appearance actually changed.
        paint_key = (
            state,
            mouse_held,
            round(self._hover_remaining_s, 1),
            round(self._hover_intent_progress, 1),
            round(pinch_ratio, 2) if (pinch_ratio is not None and state in (GestureState.POINTER_ACTIVE, GestureState.PINCH_PENDING)) else None,
            round(self._pulse, 1) if state == GestureState.ZOOMING else 0.0,
        )
        if paint_key != self._last_paint_key:
            self._last_paint_key = paint_key
            self.update()

    def paintEvent(self, event) -> None:
        if not self._control_enabled or self._cursor_pos is None or self._state == GestureState.PAUSED:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = float(self._RETICLE_ORIGIN_X)
        cy = float(self._RETICLE_ORIGIN_Y)

        if self._state == GestureState.DRAGGING or self._mouse_held:
            color = QColor("#22C55E")
            radius = 18.0
            pen_w = 2.0
        elif self._state == GestureState.HOVER_LOCKED:
            color = QColor("#3B82F6")
            radius = 20.0
            pen_w = 2.0
        elif self._state == GestureState.PINCH_PENDING:
            color = QColor("#3B82F6")
            radius = 11.0
            pen_w = 2.2
        elif self._state == GestureState.ZOOMING:
            color = QColor("#60A5FA")
            radius = 21.0 + 3.0 * (0.5 - abs(self._pulse - 0.5))
            pen_w = 2.0
        elif self._state == GestureState.WINDOW_MANIPULATION:
            color = QColor("#A78BFA")
            radius = 22.0
            pen_w = 2.0
        elif self._state == GestureState.SCROLLING:
            color = QColor("#F4F4F5")
            radius = 15.0
            pen_w = 1.6
        elif self._state == GestureState.TRACKING_LOST:
            color = QColor("#EF4444")
            radius = 16.0
            pen_w = 1.6
        else:
            color = QColor(244, 244, 245, 190)
            radius = 14.0
            pen_w = 1.4

        painter.setPen(QPen(color, pen_w))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        if self._state in (GestureState.IDLE, GestureState.POINTER_ACTIVE) and self._hover_intent_progress > 0.02:
            arc_r = radius + 4.0
            arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2.0, arc_r * 2.0)
            painter.setPen(QPen(QColor("#3B82F6"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(arc_rect, 90 * 16, int(-self._hover_intent_progress * 360 * 16))

        if self._state == GestureState.HOVER_LOCKED and self._hover_remaining_s > 0.0:
            frac = max(0.0, min(1.0, self._hover_remaining_s / self._hover_total_s))
            arc_r = radius + 5.0
            arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2.0, arc_r * 2.0)
            painter.setPen(QPen(QColor("#22C55E"), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(arc_rect, 90 * 16, int(-frac * 360 * 16))

        if self._pinch_ratio is not None and self._state in (GestureState.POINTER_ACTIVE, GestureState.PINCH_PENDING):
            closeness = max(0.0, min(1.0, (0.75 - self._pinch_ratio) / 0.45))
            if closeness > 0.15:
                inner_r = max(3.0, radius * (0.85 - 0.60 * closeness))
                painter.setPen(QPen(QColor(59, 130, 246, int(120 + 130 * closeness)), 1.5))
                painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

        badge = ""
        badge_w = 58
        if self._state == GestureState.HOVER_LOCKED:
            badge = f"PALM · {self._hover_remaining_s:.1f}s"
            badge_w = 96
        elif self._state == GestureState.DRAGGING:
            badge = "DRAG"
        elif self._state == GestureState.ZOOMING:
            badge = "ZOOM"
        elif self._state == GestureState.WINDOW_MANIPULATION:
            badge = "WINDOW"
        elif self._state == GestureState.SCROLLING:
            badge = "SCROLL"

        if badge:
            painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Medium))
            rect = QRectF(cx + radius + 10, cy - 11, badge_w, 22)
            painter.setBrush(QColor(23, 23, 26, 235))
            painter.setPen(QPen(QColor("#323238"), 1.0))
            painter.drawRoundedRect(rect, 6, 6)
            painter.setPen(QColor("#86EFAC") if self._state == GestureState.HOVER_LOCKED else color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, badge)
