"""Transparent, click-through desktop overlay showing cursor reticle and gesture feedback."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from ..gestures.gesture_state import GestureState

if sys.platform == "win32":
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_LAYERED = 0x00080000
    WS_EX_NOACTIVATE = 0x08000000
    WS_EX_TOOLWINDOW = 0x00000080


class CursorOverlay(QWidget):
    """Full-virtual-desktop click-through overlay that never steals focus."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowTitle("AETHER Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._cursor_pos: tuple[int, int] | None = None
        self._state: GestureState = GestureState.IDLE
        self._gesture_label: str = ""
        self._control_enabled: bool = False
        self._pinch_ratio: float | None = None
        self._mouse_held: bool = False
        self._warning: str = ""
        self._pulse: float = 0.0

        self._fit_virtual_screen()

    def _fit_virtual_screen(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        geo = app.primaryScreen().virtualGeometry()
        self.setGeometry(geo)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_win32_clickthrough()

    def _apply_win32_clickthrough(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            u32 = ctypes.windll.user32
            style = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            u32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception:
            pass

    def update_telemetry(
        self,
        cursor_px: tuple[int, int] | None,
        state: GestureState,
        gesture_label: str,
        control_enabled: bool,
        pinch_ratio: float | None = None,
        mouse_held: bool = False,
        warning: str = "",
    ) -> None:
        self._cursor_pos = cursor_px
        self._state = state
        self._gesture_label = gesture_label
        self._control_enabled = control_enabled
        self._pinch_ratio = pinch_ratio
        self._mouse_held = mouse_held
        self._warning = warning
        self._pulse = (self._pulse + 0.08) % 1.0
        self.update()

    def paintEvent(self, event) -> None:
        if not self._control_enabled and not self._warning:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Draw subtle tracking-lost / quality warning banner at top center
        if self._warning or self._state == GestureState.TRACKING_LOST:
            text = self._warning or "Tracking Lost — Controls Frozen"
            w = max(240, min(420, len(text) * 9 + 48))
            h = 34
            x = (self.width() - w) * 0.5
            y = 18
            painter.setBrush(QColor(18, 12, 22, 210))
            painter.setPen(QPen(QColor(255, 179, 0, 210), 1.4))
            painter.drawRoundedRect(QRectF(x, y, w, h), 10, 10)
            painter.setPen(QColor(255, 224, 130))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
            painter.drawText(QRectF(x, y, w, h), Qt.AlignmentFlag.AlignCenter, f"⚠  {text}")

        if self._cursor_pos is None or self._state == GestureState.PAUSED:
            return

        # Convert global screen px to overlay-local widget coords (accounting for DPI)
        local = self.mapFromGlobal(QPointF(float(self._cursor_pos[0]), float(self._cursor_pos[1])).toPoint())
        cx, cy = float(local.x()), float(local.y())

        # Color & radius driven by current FSM state
        if self._state == GestureState.DRAGGING or self._mouse_held:
            color = QColor(0, 230, 118, 220)
            radius = 20.0
            pen_w = 2.6
        elif self._state == GestureState.PINCH_PENDING:
            color = QColor(0, 229, 255, 240)
            radius = 12.0
            pen_w = 2.8
        elif self._state == GestureState.ZOOMING:
            color = QColor(41, 121, 255, 235)
            radius = 24.0 + 4.0 * (0.5 - abs(self._pulse - 0.5))
            pen_w = 2.4
        elif self._state == GestureState.WINDOW_MANIPULATION:
            color = QColor(124, 77, 255, 235)
            radius = 26.0
            pen_w = 2.6
        elif self._state == GestureState.SCROLLING:
            color = QColor(0, 229, 255, 200)
            radius = 16.0
            pen_w = 2.0
        elif self._state == GestureState.TRACKING_LOST:
            color = QColor(255, 82, 82, 180)
            radius = 18.0
            pen_w = 2.0
        else:
            color = QColor(0, 229, 255, 165)
            radius = 16.0
            pen_w = 1.6

        # Outer reticle ring
        pen = QPen(color, pen_w)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # Pinch closure inner arc feedback
        if self._pinch_ratio is not None and self._state in (GestureState.POINTER_ACTIVE, GestureState.PINCH_PENDING):
            closeness = max(0.0, min(1.0, (0.75 - self._pinch_ratio) / 0.45))
            if closeness > 0.15:
                inner_r = max(3.0, radius * (0.85 - 0.60 * closeness))
                c2 = QColor(0, 229, 255, int(110 + 130 * closeness))
                painter.setPen(QPen(c2, 1.6))
                painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

        # Mode indicators near ring
        badge = ""
        if self._state == GestureState.DRAGGING:
            badge = "DRAG"
        elif self._state == GestureState.ZOOMING:
            badge = "ZOOM"
        elif self._state == GestureState.WINDOW_MANIPULATION:
            badge = "WIN"
        elif self._state == GestureState.SCROLLING:
            badge = "SCROLL"

        if badge:
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            rect = QRectF(cx + radius + 6, cy - 10, 56, 20)
            painter.setBrush(QColor(7, 11, 18, 195))
            painter.setPen(QPen(color, 1.0))
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, badge)
