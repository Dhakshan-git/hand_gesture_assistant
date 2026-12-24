"""Main AETHER spatial-computing dashboard window."""

from __future__ import annotations

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..calibration.profile_manager import ProfileManager, safe_profile_stem
from ..engine.runtime import AetherRuntime
from ..gestures.gesture_state import GestureState
from .calibration_wizard import CalibrationWizard
from .overlay import CursorOverlay
from .settings import SettingsDialog
from .system_tray import AetherSystemTray, create_aether_icon


def _format_hotkey(spec: str) -> str:
    """Convert pynput hotkey format (e.g. '<ctrl>+<alt>+<esc>') to display text."""
    if not spec:
        return ""
    parts = [p.strip().strip("<>").capitalize() for p in spec.split("+") if p.strip()]
    return "+".join(parts)

_GESTURE_SWITCHES: tuple[tuple[str, str], ...] = (
    ("pointer", "Pointer Move"),
    ("hover_palm", "Hybrid Palm Click"),
    ("two_hand_trigger", "2-Hand Trigger"),
    ("left_click", "Left Click"),
    ("double_click", "Double Click"),
    ("right_click", "Right Click"),
    ("drag", "Drag & Drop"),
    ("scroll", "2-Finger Swipe"),
    ("zoom", "2-Hand Zoom"),
    ("window_manipulation", "Window Grab"),
    ("pause_resume", "Fist / Palm Pause"),
)


class AetherDashboard(QMainWindow):
    """Primary desktop control console for AETHER."""

    def __init__(
        self,
        runtime: AetherRuntime,
        show_overlay: bool = True,
        minimize_to_tray: bool = True,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.minimize_to_tray = minimize_to_tray
        self.profile_manager = ProfileManager()
        self._quitting = False

        self.setWindowTitle("AETHER — Touchless Computer Control")
        self.setWindowIcon(create_aether_icon(active=False))
        self.setMinimumSize(1120, 720)

        self._emergency_hotkey_label = _format_hotkey(
            str(self.runtime.config.get("safety", {}).get("emergency_hotkey", "<ctrl>+<alt>+<esc>"))
        )

        self.overlay = CursorOverlay(monitors=self.runtime.display.monitors)
        self._overlay_enabled = bool(show_overlay)

        self._build_ui()
        self._reload_profiles()

        self.tray = AetherSystemTray(
            parent=self,
            on_show=self._restore_from_tray,
            on_toggle_control=self._toggle_control,
            on_toggle_pause=self._toggle_pause,
            on_toggle_overlay=self._toggle_overlay,
            on_emergency_stop=self._emergency_stop,
            on_quit=self._quit_app,
            emergency_hotkey_label=self._emergency_hotkey_label,
        )
        self.tray.show()

        self._last_ui_mode: tuple[bool, bool] | None = None
        self._last_pill_key: tuple[str, str] | None = None
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._refresh_ui)
        self._ui_timer.start(100 if self.runtime.max_fps_mode else 33)

    def _make_card(self) -> QFrame:
        f = QFrame()
        f.setObjectName("Card")
        return f

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(12)

        # Header bar (clean minimal top bar with hairline bottom divider)
        header_bar = QFrame()
        header_bar.setObjectName("HeaderBar")
        header = QHBoxLayout(header_bar)
        header.setContentsMargins(0, 0, 0, 12)
        header.setSpacing(8)
        brand_col = QVBoxLayout()
        brand_col.setSpacing(2)
        title = QLabel("AETHER")
        title.setObjectName("BrandTitle")
        sub = QLabel("Touchless gesture control  ·  Local engine")
        sub.setObjectName("Subtitle")
        brand_col.addWidget(title)
        brand_col.addWidget(sub)
        header.addLayout(brand_col)
        header.addStretch()

        self.lbl_state_pill = QLabel("●  STANDBY")
        self.lbl_state_pill.setObjectName("StatePill")
        header.addWidget(self.lbl_state_pill)

        self.btn_overlay = QPushButton("Overlay On" if self._overlay_enabled else "Overlay Off")
        self.btn_overlay.setObjectName("GhostBtn")
        self.btn_overlay.clicked.connect(self._toggle_overlay)
        header.addWidget(self.btn_overlay)

        self.btn_settings = QPushButton("Settings")
        self.btn_settings.setObjectName("GhostBtn")
        self.btn_settings.clicked.connect(self._open_settings)
        header.addWidget(self.btn_settings)

        self.btn_calibrate = QPushButton("Calibrate")
        self.btn_calibrate.setObjectName("GhostBtn")
        self.btn_calibrate.clicked.connect(self._open_calibration)
        header.addWidget(self.btn_calibrate)
        outer.addWidget(header_bar)

        # Main split: Left = Live camera + telemetry strip, Right = Controls
        body = QHBoxLayout()
        body.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        preview_card = QFrame()
        preview_card.setObjectName("PreviewCard")
        p_layout = QVBoxLayout(preview_card)
        p_layout.setContentsMargins(8, 8, 8, 8)
        self.lbl_preview = QLabel("Initializing camera and MediaPipe Hand Landmarker...")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(640, 420)
        self.lbl_preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.lbl_preview.setStyleSheet(
            "background-color: #09090B; border-radius: 8px; color: #71717A; font-size: 12px;"
        )
        p_layout.addWidget(self.lbl_preview, stretch=1)
        left_col.addWidget(preview_card, stretch=1)

        # Telemetry metrics row
        metrics_card = self._make_card()
        m_grid = QGridLayout(metrics_card)
        m_grid.setContentsMargins(14, 10, 14, 10)
        self.val_gesture = self._add_metric(m_grid, 0, 0, "ACTIVE GESTURE", "Ready")
        self.val_fps = self._add_metric(m_grid, 0, 1, "FPS", "0.0")
        self.val_inf = self._add_metric(m_grid, 0, 2, "INFERENCE", "0.0 ms")
        self.val_e2e = self._add_metric(m_grid, 0, 3, "E2E LATENCY", "0.0 ms")
        self.val_hands = self._add_metric(m_grid, 0, 4, "HANDS", "0")

        # Quality + confidence bars
        q_lbl = QLabel("CAMERA QUALITY")
        q_lbl.setObjectName("MetricLabel")
        self.bar_quality = QProgressBar()
        self.bar_quality.setRange(0, 100)
        c_lbl = QLabel("TRACKING CONFIDENCE")
        c_lbl.setObjectName("MetricLabel")
        self.bar_conf = QProgressBar()
        self.bar_conf.setRange(0, 100)

        m_grid.addWidget(q_lbl, 2, 0, 1, 2)
        m_grid.addWidget(self.bar_quality, 3, 0, 1, 2)
        m_grid.addWidget(c_lbl, 2, 2, 1, 2)
        m_grid.addWidget(self.bar_conf, 3, 2, 1, 2)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setObjectName("WarningText")
        m_grid.addWidget(self.lbl_warning, 3, 4)
        left_col.addWidget(metrics_card)

        # Quick action bar
        action_card = self._make_card()
        a_layout = QHBoxLayout(action_card)
        a_layout.setContentsMargins(12, 10, 12, 10)
        self.btn_start = QPushButton("ACTIVATE CONTROL")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setMinimumHeight(42)
        self.btn_start.clicked.connect(self._toggle_control)

        self.btn_pause = QPushButton("PAUSE")
        self.btn_pause.setMinimumHeight(42)
        self.btn_pause.clicked.connect(self._toggle_pause)

        estop_text = (
            f"EMERGENCY STOP  ({self._emergency_hotkey_label})"
            if self._emergency_hotkey_label
            else "EMERGENCY STOP"
        )
        self.btn_estop = QPushButton(estop_text)
        self.btn_estop.setObjectName("DangerBtn")
        self.btn_estop.setMinimumHeight(42)
        self.btn_estop.clicked.connect(self._emergency_stop)

        a_layout.addWidget(self.btn_start, stretch=2)
        a_layout.addWidget(self.btn_pause, stretch=1)
        a_layout.addWidget(self.btn_estop, stretch=2)
        left_col.addWidget(action_card)
        body.addLayout(left_col, stretch=3)

        # Right control column
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Mode & Profile card
        prof_card = self._make_card()
        pl = QVBoxLayout(prof_card)
        pl.setContentsMargins(14, 12, 14, 12)
        lbl_p = QLabel("PROFILE & SAFETY")
        lbl_p.setObjectName("SectionTitle")
        pl.addWidget(lbl_p)

        self.profile_combo = QComboBox()
        self.profile_combo.currentTextChanged.connect(self._on_profile_selected)
        pl.addWidget(self.profile_combo)

        self.chk_sim = QCheckBox("Simulation Mode (log actions, no OS input)")
        self.chk_sim.setChecked(self.runtime.simulation_mode)
        self.chk_sim.toggled.connect(self.runtime.set_simulation_mode)
        pl.addWidget(self.chk_sim)

        self.chk_max_fps = QCheckBox("Maximum FPS Mode (bypass FX, 60 FPS target)")
        self.chk_max_fps.setChecked(self.runtime.max_fps_mode)
        self.chk_max_fps.toggled.connect(self._on_max_fps_toggled)
        pl.addWidget(self.chk_max_fps)

        self.lbl_pinch_info = QLabel("Pinch: —  ·  Cursor: —")
        self.lbl_pinch_info.setObjectName("MonoValue")
        pl.addWidget(self.lbl_pinch_info)
        right_col.addWidget(prof_card)

        # Sensitivity card
        sens_card = self._make_card()
        sl = QVBoxLayout(sens_card)
        sl.setContentsMargins(14, 12, 14, 12)
        lbl_s = QLabel("CURSOR SENSITIVITY & SMOOTHING")
        lbl_s.setObjectName("SectionTitle")
        sl.addWidget(lbl_s)

        row_s = QHBoxLayout()
        self.slider_sens = QSlider(Qt.Orientation.Horizontal)
        self.slider_sens.setRange(40, 250)
        self.slider_sens.setValue(int(round(self.runtime.mapper.sensitivity * 100)))
        self.slider_sens.valueChanged.connect(self._on_sens_changed)
        self.lbl_sens_val = QLabel(f"{self.runtime.mapper.sensitivity:.2f}x")
        self.lbl_sens_val.setObjectName("MonoValue")
        self.lbl_sens_val.setMinimumWidth(46)
        self.lbl_sens_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_s.addWidget(self.slider_sens)
        row_s.addWidget(self.lbl_sens_val)
        sl.addLayout(row_s)

        row_sm = QHBoxLayout()
        lbl_sm = QLabel("Stability")
        lbl_sm.setObjectName("MutedText")
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self.slider_smooth.setRange(20, 400)
        self.slider_smooth.setValue(int(round(self.runtime.mapper.filter.min_cutoff * 100)))
        self.slider_smooth.valueChanged.connect(self._on_smooth_changed)
        self.lbl_smooth_val = QLabel(f"{self.runtime.mapper.filter.min_cutoff:.2f} Hz")
        self.lbl_smooth_val.setObjectName("MonoValue")
        self.lbl_smooth_val.setMinimumWidth(56)
        self.lbl_smooth_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_sm.addWidget(lbl_sm)
        row_sm.addWidget(self.slider_smooth)
        row_sm.addWidget(self.lbl_smooth_val)
        sl.addLayout(row_sm)
        right_col.addWidget(sens_card)

        # Gesture switches card
        gst_card = self._make_card()
        gl = QVBoxLayout(gst_card)
        gl.setContentsMargins(14, 12, 14, 12)
        lbl_g = QLabel("GESTURE CONTROLS")
        lbl_g.setObjectName("SectionTitle")
        gl.addWidget(lbl_g)

        self._gesture_checks: dict[str, QCheckBox] = {}
        g_grid = QGridLayout()
        g_grid.setVerticalSpacing(6)
        for idx, (key, label) in enumerate(_GESTURE_SWITCHES):
            cb = QCheckBox(label)
            cb.setChecked(bool(self.runtime.gesture_engine.enabled.get(key, True)))
            cb.toggled.connect(lambda checked, k=key: self._on_gesture_toggled(k, checked))
            g_grid.addWidget(cb, idx // 2, idx % 2)
            self._gesture_checks[key] = cb
        gl.addLayout(g_grid)
        right_col.addWidget(gst_card)

        # Compact reference card
        ref_card = self._make_card()
        rl = QVBoxLayout(ref_card)
        rl.setContentsMargins(14, 10, 14, 10)
        lbl_r = QLabel("QUICK REFERENCE")
        lbl_r.setObjectName("SectionTitle")
        rl.addWidget(lbl_r)
        ref_text = QLabel(
            "Index up  ·  Move fast to pass, slow down to lock (2s)\n"
            "Open palm  ·  Pre-anchored click anywhere or while locked\n"
            "2-Hand Trigger  ·  Off-hand pinch/palm = 1×  ·  Off-hand fist = 2×\n"
            "Two-finger swipe  ·  Smooth scroll with inertia\n"
            "Thumb + Index hold  ·  Stabilized drag & drop\n"
            "Two-hand pinch / fist  ·  Zoom  /  Move & resize window\n"
            "Hold fist / open palm  ·  Pause / resume"
        )
        ref_text.setObjectName("MutedText")
        rl.addWidget(ref_text)
        right_col.addWidget(ref_card, stretch=1)

        body.addLayout(right_col, stretch=1)
        outer.addLayout(body, stretch=1)

    def _add_metric(self, grid: QGridLayout, row: int, col: int, label: str, initial: str) -> QLabel:
        lbl = QLabel(label)
        lbl.setObjectName("MetricLabel")
        val = QLabel(initial)
        val.setObjectName("MetricValue")
        grid.addWidget(lbl, row, col)
        grid.addWidget(val, row + 1, col)
        return val

    def _reload_profiles(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("Generalized Defaults")
        for name in self.profile_manager.list_profiles():
            self.profile_combo.addItem(name)
        self.profile_combo.blockSignals(False)

    def _sync_sliders_from_runtime(self) -> None:
        sens = float(self.runtime.mapper.sensitivity)
        cutoff = float(self.runtime.mapper.filter.min_cutoff)
        self.slider_sens.blockSignals(True)
        self.slider_sens.setValue(int(round(sens * 100)))
        self.slider_sens.blockSignals(False)
        self.lbl_sens_val.setText(f"{sens:.2f}x")
        self.slider_smooth.blockSignals(True)
        self.slider_smooth.setValue(int(round(cutoff * 100)))
        self.slider_smooth.blockSignals(False)
        self.lbl_smooth_val.setText(f"{cutoff:.2f} Hz")

    def _sync_gesture_checks_from_runtime(self) -> None:
        for key, cb in self._gesture_checks.items():
            cb.blockSignals(True)
            cb.setChecked(bool(self.runtime.gesture_engine.enabled.get(key, True)))
            cb.blockSignals(False)

    def _on_profile_selected(self, name: str) -> None:
        if not name:
            return
        if name == "Generalized Defaults":
            self.runtime.reset_to_defaults(persist=True)
            self._sync_sliders_from_runtime()
            self._sync_gesture_checks_from_runtime()
            return
        try:
            prof = self.profile_manager.load(name)
            self.runtime.apply_profile(prof, persist=True)
            self._sync_sliders_from_runtime()
        except Exception as exc:
            QMessageBox.warning(self, "Profile Error", str(exc))

    def _on_sens_changed(self, value: int) -> None:
        sens = value / 100.0
        self.lbl_sens_val.setText(f"{sens:.2f}x")
        self.runtime.update_settings({"cursor": {"sensitivity": sens}}, persist=True)

    def _on_smooth_changed(self, value: int) -> None:
        cutoff = value / 100.0
        self.lbl_smooth_val.setText(f"{cutoff:.2f} Hz")
        self.runtime.update_settings({"cursor": {"smoothing": {"min_cutoff": cutoff}}}, persist=True)

    def _on_gesture_toggled(self, key: str, checked: bool) -> None:
        self.runtime.update_settings({"gestures": {"enabled": {key: checked}}}, persist=True)

    def _toggle_control(self) -> None:
        new_state = not self.runtime.control_enabled
        self.runtime.set_control_enabled(new_state)
        self._sync_buttons()

    def _toggle_pause(self) -> None:
        self.runtime.toggle_pause()
        self._sync_buttons()

    def _emergency_stop(self) -> None:
        self.runtime.emergency_stop()
        self._sync_buttons()

    def _on_max_fps_toggled(self, checked: bool) -> None:
        self.runtime.set_max_fps_mode(checked, persist=True)
        self._ui_timer.setInterval(100 if checked else 33)

    def _toggle_overlay(self) -> None:
        self._overlay_enabled = not self._overlay_enabled
        if self._overlay_enabled:
            self.btn_overlay.setText("Overlay On")
        else:
            self.overlay.hide()
            self.btn_overlay.setText("Overlay Off")

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.runtime, self)
        if dlg.exec():
            self._sync_sliders_from_runtime()

    def _open_calibration(self) -> None:
        wiz = CalibrationWizard(self.runtime, self.profile_manager, self)
        if wiz.exec() and wiz.saved_profile is not None:
            self._reload_profiles()
            stem = safe_profile_stem(wiz.saved_profile.name)
            idx = self.profile_combo.findText(stem)
            if idx >= 0:
                self.profile_combo.blockSignals(True)
                self.profile_combo.setCurrentIndex(idx)
                self.profile_combo.blockSignals(False)
            self._sync_sliders_from_runtime()

    def _sync_buttons(self) -> None:
        active = self.runtime.control_enabled
        paused = self.runtime.is_paused
        mode = (active, paused)
        if mode == self._last_ui_mode:
            return
        self._last_ui_mode = mode
        self.btn_start.setProperty("active", "true" if active else "false")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        self.btn_start.setText("STOP CONTROL" if active else "ACTIVATE CONTROL")
        self.btn_pause.setText("RESUME" if paused else "PAUSE")
        self.setWindowIcon(create_aether_icon(active=(active and not paused)))
        self.tray.update_status(active, paused)

    def _refresh_ui(self) -> None:
        snap = self.runtime.latest_snapshot()
        self._sync_buttons()
        if snap is None:
            return

        if snap.preview_bgr is not None:
            rgb = cv2.cvtColor(snap.preview_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img).scaled(
                self.lbl_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_preview.setPixmap(pix)
        elif snap.tracker_error:
            self.lbl_preview.setText(snap.tracker_error)
        elif not snap.camera_connected:
            self.lbl_preview.setText(snap.camera_error or "Camera disconnected — attempting reconnect...")

        # Status pill (Modern Minimal muted fills + crisp semantic borders)
        if snap.emergency_stopped:
            pill_text, pill_fg, pill_bg, pill_bd = "EMERGENCY STOP", "#FCA5A5", "#241315", "#7F1D1D"
        elif snap.simulation_mode and snap.control_enabled:
            pill_text, pill_fg, pill_bg, pill_bd = "SIMULATION", "#93C5FD", "#111B2E", "#1E40AF"
        elif snap.control_enabled and not snap.paused:
            pill_text, pill_fg, pill_bg, pill_bd = snap.state.value, "#86EFAC", "#0F2417", "#166534"
        elif snap.paused:
            pill_text, pill_fg, pill_bg, pill_bd = "PAUSED", "#FCD34D", "#231B0E", "#854D0E"
        else:
            pill_text, pill_fg, pill_bg, pill_bd = "STANDBY", "#E4E4E7", "#1F1F23", "#323238"

        pill_key = (pill_text, pill_fg)
        if pill_key != self._last_pill_key:
            self._last_pill_key = pill_key
            self.lbl_state_pill.setText(f"●  {pill_text}")
            self.lbl_state_pill.setStyleSheet(
                f"background-color: {pill_bg}; border: 1px solid {pill_bd};"
                f"border-radius: 11px; padding: 4px 12px; color: {pill_fg};"
                f"font-size: 11px; font-weight: 600; letter-spacing: 0.6px;"
            )

        if self.chk_sim.isChecked() != snap.simulation_mode:
            self.chk_sim.blockSignals(True)
            self.chk_sim.setChecked(snap.simulation_mode)
            self.chk_sim.blockSignals(False)
        if self.chk_max_fps.isChecked() != snap.max_fps_mode:
            self.chk_max_fps.blockSignals(True)
            self.chk_max_fps.setChecked(snap.max_fps_mode)
            self.chk_max_fps.blockSignals(False)
            self._ui_timer.setInterval(100 if snap.max_fps_mode else 33)

        self.val_gesture.setText(snap.gesture_label)
        self.val_fps.setText(f"{snap.perf.fps:.1f}")
        self.val_inf.setText(f"{snap.perf.inference_ms:.1f} ms")
        self.val_e2e.setText(f"{snap.perf.end_to_end_median_ms:.1f} ms")
        self.val_hands.setText(str(snap.hands_visible))
        self.bar_quality.setValue(int(round(snap.quality.score * 100)))
        self.bar_conf.setValue(int(round(snap.confidence * 100)))

        warn = ""
        if snap.tracker_error:
            warn = snap.tracker_error
        elif snap.quality.warnings:
            warn = snap.quality.warnings[0]
        self.lbl_warning.setText(f"⚠ {warn}" if warn else "")

        pr = f"{snap.pinch_ratio:.2f}" if snap.pinch_ratio is not None else "—"
        cur = f"{snap.cursor_px[0]}, {snap.cursor_px[1]}" if snap.cursor_px is not None else "—"
        cap = f"  ·  Cap: {snap.perf.capture_fps:.0f}" if snap.perf.capture_fps > 0 else ""
        ops = f"  ·  FX: {','.join(snap.applied_ops)}" if snap.applied_ops else ""
        self.lbl_pinch_info.setText(f"Pinch: {pr}  ·  Cursor: {cur}{cap}{ops}")

        if self._overlay_enabled:
            self.overlay.update_telemetry(
                cursor_px=snap.cursor_px,
                state=snap.state,
                gesture_label=snap.gesture_label,
                control_enabled=snap.control_enabled and not snap.paused,
                pinch_ratio=snap.pinch_ratio,
                mouse_held=snap.mouse_button_held,
                warning=warn if (snap.control_enabled and not snap.quality.is_reliable) else "",
                hover_remaining_s=snap.hover_pause_remaining_s,
                hover_total_s=self.runtime.gesture_engine.hover_pause_s,
                hover_target_name=snap.hover_target_name,
                hover_intent_progress=snap.hover_intent_progress,
            )

    def _restore_from_tray(self) -> None:
        self.runtime.set_preview_enabled(True)
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _shutdown_once(self) -> None:
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        self._ui_timer.stop()
        self.overlay.close()
        self.tray.hide()
        self.runtime.stop()

    def _quit_app(self) -> None:
        self._quitting = True
        self._shutdown_once()
        self.close()

    def closeEvent(self, event) -> None:
        if self.minimize_to_tray and not self._quitting and self.tray.isVisible():
            event.ignore()
            self.runtime.set_preview_enabled(False)
            self.hide()
            hint = f" Use {self._emergency_hotkey_label} for Emergency Stop." if self._emergency_hotkey_label else ""
            self.tray.showMessage(
                "AETHER",
                f"Running in background.{hint}",
                self.tray.MessageIcon.Information,
                2000,
            )
            return
        self._shutdown_once()
        event.accept()
