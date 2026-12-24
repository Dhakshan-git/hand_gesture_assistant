"""System tray icon and quick-control menu for AETHER."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_aether_icon(active: bool = False) -> QIcon:
    """Generate a minimal matte rounded-square reticle icon matching aether.ico."""
    size = 64
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor("#111113"))
    p.setPen(QPen(QColor("#2E2E34"), 2))
    p.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)
    p.setPen(QPen(QColor("#F4F4F5"), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawArc(14, 14, size - 28, size - 28, 35 * 16, 110 * 16)
    p.drawArc(14, 14, size - 28, size - 28, 215 * 16, 110 * 16)
    dot_color = QColor("#22C55E") if active else QColor("#3B82F6")
    p.setBrush(dot_color)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(size // 2 - 6, size // 2 - 6, 12, 12)
    p.end()
    return QIcon(pm)


class AetherSystemTray(QSystemTrayIcon):
    """Provides pause, resume, overlay toggle, emergency stop, and restore from tray."""

    def __init__(
        self,
        parent,
        on_show,
        on_toggle_control,
        on_toggle_pause,
        on_toggle_overlay,
        on_emergency_stop,
        on_quit,
        emergency_hotkey_label: str = "Ctrl+Alt+Esc",
    ) -> None:
        super().__init__(create_aether_icon(active=False), parent)
        self.setToolTip("AETHER — Touchless Control (Standby)")

        menu = QMenu()
        self.act_show = QAction("Show Dashboard", menu)
        self.act_show.triggered.connect(on_show)
        menu.addAction(self.act_show)
        menu.addSeparator()

        self.act_control = QAction("Start OS Control", menu)
        self.act_control.triggered.connect(on_toggle_control)
        menu.addAction(self.act_control)

        self.act_pause = QAction("Pause / Resume", menu)
        self.act_pause.triggered.connect(on_toggle_pause)
        menu.addAction(self.act_pause)

        self.act_overlay = QAction("Toggle Cursor Overlay", menu)
        self.act_overlay.triggered.connect(on_toggle_overlay)
        menu.addAction(self.act_overlay)
        menu.addSeparator()

        stop_label = f"Emergency Stop ({emergency_hotkey_label})" if emergency_hotkey_label else "Emergency Stop"
        self.act_stop = QAction(stop_label, menu)
        self.act_stop.triggered.connect(on_emergency_stop)
        menu.addAction(self.act_stop)

        self.act_quit = QAction("Quit AETHER", menu)
        self.act_quit.triggered.connect(on_quit)
        menu.addAction(self.act_quit)

        self.setContextMenu(menu)
        self.activated.connect(
            lambda reason: on_show() if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None
        )

    def update_status(self, control_enabled: bool, paused: bool) -> None:
        self.setIcon(create_aether_icon(active=(control_enabled and not paused)))
        if control_enabled and not paused:
            self.setToolTip("AETHER — Active")
            self.act_control.setText("Stop OS Control")
            self.act_pause.setText("Pause Tracking")
        elif paused:
            self.setToolTip("AETHER — Paused")
            self.act_control.setText("Stop OS Control" if control_enabled else "Start OS Control")
            self.act_pause.setText("Resume Tracking")
        else:
            self.setToolTip("AETHER — Standby")
            self.act_control.setText("Start OS Control")
            self.act_pause.setText("Pause Tracking")
