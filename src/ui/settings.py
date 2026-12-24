"""Settings dialog for camera, preprocessing, cursor mapping, smoothing, and presets."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..camera.capture import enumerate_cameras
from ..config_loader import deep_merge, load_camera_profiles, load_gesture_profiles
from ..engine.runtime import AetherRuntime


class SettingsDialog(QDialog):
    """Configures AETHER runtime parameters live and persists them locally."""

    _cameras_found = Signal(list)

    def __init__(self, runtime: AetherRuntime, parent=None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle("AETHER — Settings")
        self.setMinimumSize(520, 460)
        self._cameras_found.connect(self._on_cameras_found)
        self._build_ui()
        self._start_camera_probe()

    def _start_camera_probe(self) -> None:
        cam_cfg = self.runtime.config.get("camera", {})
        active_idx = int(cam_cfg.get("device_index", 0))
        backend = str(cam_cfg.get("backend", "dshow"))

        def _worker() -> None:
            cams = enumerate_cameras(max_index=4, backend=backend, skip_indices={active_idx})
            self._cameras_found.emit([(c.index, c.name) for c in cams])

        threading.Thread(target=_worker, name="AetherCamProbe", daemon=True).start()

    def _on_cameras_found(self, found: list) -> None:
        try:
            existing = {self.cam_combo.itemData(i) for i in range(self.cam_combo.count())}
            for idx, name in found:
                if idx not in existing:
                    self.cam_combo.addItem(name, idx)
        except RuntimeError:
            pass

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)

        cfg = self.runtime.config
        cam_cfg = cfg.get("camera", {})
        pre_cfg = cam_cfg.get("preprocessing", {})
        cur_cfg = cfg.get("cursor", {})
        sm_cfg = cur_cfg.get("smoothing", {})
        trk_cfg = cfg.get("tracking", {})
        gst_cfg = cfg.get("gestures", {})
        pinch_cfg = gst_cfg.get("pinch", {})
        scroll_cfg = gst_cfg.get("scroll", {})
        zoom_cfg = gst_cfg.get("zoom", {})
        hp_cfg = gst_cfg.get("hover_palm", {})

        # Camera tab
        cam_tab = QWidget()
        cam_form = QFormLayout(cam_tab)
        self.cam_combo = QComboBox()
        active_idx = int(cam_cfg.get("device_index", 0))
        cur_w = int(cam_cfg.get("width", 640))
        cur_h = int(cam_cfg.get("height", 480))
        self.cam_combo.addItem(f"Camera {active_idx} (Current {cur_w}x{cur_h})", active_idx)
        cam_form.addRow("Camera device:", self.cam_combo)

        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["dshow", "msmf", "any"])
        self.backend_combo.setCurrentText(str(cam_cfg.get("backend", "dshow")).lower())
        cam_form.addRow("Capture backend:", self.backend_combo)

        self.cam_preset = QComboBox()
        self.cam_preset.addItem("(Keep custom)", "")
        for key, prof in load_camera_profiles().items():
            self.cam_preset.addItem(prof.get("display_name", key), key)
        cam_form.addRow("Camera preset:", self.cam_preset)

        self.res_combo = QComboBox()
        for label, w, h in (("640 × 480 (Low Latency)", 640, 480), ("1280 × 720 (HD)", 1280, 720)):
            self.res_combo.addItem(label, (w, h))
        self.res_combo.setCurrentIndex(1 if cur_w >= 1280 else 0)
        cam_form.addRow("Resolution:", self.res_combo)

        self.spin_fps_hint = QSpinBox()
        self.spin_fps_hint.setRange(15, 60)
        self.spin_fps_hint.setValue(int(cam_cfg.get("fps", 30)))
        cam_form.addRow("Target FPS:", self.spin_fps_hint)

        self.chk_mirror = QCheckBox("Mirror camera (selfie view)")
        self.chk_mirror.setChecked(bool(cam_cfg.get("mirror", True)))
        cam_form.addRow("", self.chk_mirror)

        self.pre_mode = QComboBox()
        self.pre_mode.addItems(["adaptive", "force", "off"])
        self.pre_mode.setCurrentText(str(pre_cfg.get("mode", "adaptive")))
        cam_form.addRow("Preprocessing mode:", self.pre_mode)

        self.chk_denoise = QCheckBox("Mild bilateral denoise (low light)")
        self.chk_denoise.setChecked(bool(pre_cfg.get("denoise", False)))
        cam_form.addRow("", self.chk_denoise)

        self.chk_sharpen = QCheckBox("Controlled unsharp mask")
        self.chk_sharpen.setChecked(bool(pre_cfg.get("sharpen", False)))
        cam_form.addRow("", self.chk_sharpen)
        tabs.addTab(cam_tab, "Camera")

        # Cursor & Display tab
        cur_tab = QWidget()
        cur_form = QFormLayout(cur_tab)
        self.dom_hand = QComboBox()
        self.dom_hand.addItems(["Right", "Left"])
        self.dom_hand.setCurrentText(str(trk_cfg.get("dominant_hand", "Right")))
        cur_form.addRow("Dominant hand:", self.dom_hand)

        self.cursor_mode = QComboBox()
        self.cursor_mode.addItems(["absolute", "relative"])
        self.cursor_mode.setCurrentText(str(cur_cfg.get("mode", "absolute")))
        cur_form.addRow("Cursor mode:", self.cursor_mode)

        self.monitor_mode = QComboBox()
        self.monitor_mode.addItem("Primary monitor", ("primary", 0))
        self.monitor_mode.addItem("All monitors (Virtual desktop)", ("all", 0))
        for m in self.runtime.display.monitors:
            self.monitor_mode.addItem(
                f"Display {m.index + 1}: {m.width}×{m.height} (DPI {m.dpi_scale:.2f}x)",
                ("index", m.index),
            )
        cur_mmode = str(cur_cfg.get("monitor_mode", "primary"))
        cur_midx = int(cur_cfg.get("monitor_index", 0))
        target_data = (cur_mmode, cur_midx if cur_mmode == "index" else 0)
        sel_idx = self.monitor_mode.findData(target_data)
        self.monitor_mode.setCurrentIndex(max(0, sel_idx))
        cur_form.addRow("Target display:", self.monitor_mode)

        self.spin_sens = QDoubleSpinBox()
        self.spin_sens.setRange(0.4, 2.5)
        self.spin_sens.setSingleStep(0.05)
        self.spin_sens.setValue(float(cur_cfg.get("sensitivity", 1.0)))
        cur_form.addRow("Sensitivity:", self.spin_sens)

        self.spin_dead = QDoubleSpinBox()
        self.spin_dead.setRange(0.0, 8.0)
        self.spin_dead.setSingleStep(0.2)
        self.spin_dead.setValue(float(cur_cfg.get("dead_zone_px", 1.6)))
        cur_form.addRow("Dead zone (px):", self.spin_dead)

        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(0.2, 4.0)
        self.spin_cutoff.setSingleStep(0.1)
        self.spin_cutoff.setValue(float(sm_cfg.get("min_cutoff", 1.1)))
        cur_form.addRow("One Euro min_cutoff:", self.spin_cutoff)

        self.spin_beta = QDoubleSpinBox()
        self.spin_beta.setRange(0.0, 0.25)
        self.spin_beta.setDecimals(3)
        self.spin_beta.setSingleStep(0.005)
        self.spin_beta.setValue(float(sm_cfg.get("beta", 0.045)))
        cur_form.addRow("One Euro beta (speed):", self.spin_beta)
        tabs.addTab(cur_tab, "Cursor & Smoothing")

        # Gestures tab
        gst_tab = QWidget()
        gst_form = QFormLayout(gst_tab)
        self.gst_preset = QComboBox()
        self.gst_preset.addItem("(Keep custom)", "")
        for key, prof in load_gesture_profiles().items():
            self.gst_preset.addItem(prof.get("display_name", key), key)
        gst_form.addRow("Gesture preset:", self.gst_preset)

        self.chk_hover_palm = QCheckBox("Stop-first hover lock (2s) & click on Open Palm")
        self.chk_hover_palm.setChecked(bool(hp_cfg.get("enabled", True)))
        gst_form.addRow("", self.chk_hover_palm)

        self.chk_universal_palm = QCheckBox("Pre-anchored Open Palm click anywhere")
        self.chk_universal_palm.setChecked(bool(hp_cfg.get("universal_palm_click", True)))
        gst_form.addRow("", self.chk_universal_palm)

        self.chk_two_hand_trigger = QCheckBox("Two-hand Aim + Trigger (off-hand clicks)")
        self.chk_two_hand_trigger.setChecked(bool(gst_cfg.get("two_hand_trigger", {}).get("enabled", True)))
        gst_form.addRow("", self.chk_two_hand_trigger)

        self.spin_hover_intent = QDoubleSpinBox()
        self.spin_hover_intent.setRange(0.05, 1.0)
        self.spin_hover_intent.setSingleStep(0.05)
        self.spin_hover_intent.setValue(float(hp_cfg.get("intent_delay_s", 0.30)))
        gst_form.addRow("Stop-first dwell delay (s):", self.spin_hover_intent)

        self.spin_hover_pause = QDoubleSpinBox()
        self.spin_hover_pause.setRange(0.5, 5.0)
        self.spin_hover_pause.setSingleStep(0.25)
        self.spin_hover_pause.setValue(float(hp_cfg.get("pause_s", 2.0)))
        gst_form.addRow("Hover pause duration (s):", self.spin_hover_pause)

        self.spin_pinch_act = QDoubleSpinBox()
        self.spin_pinch_act.setRange(0.18, 0.58)
        self.spin_pinch_act.setSingleStep(0.02)
        self.spin_pinch_act.setValue(float(pinch_cfg.get("index_activate_ratio", 0.34)))
        gst_form.addRow("Pinch activate ratio:", self.spin_pinch_act)

        self.spin_pinch_rel = QDoubleSpinBox()
        self.spin_pinch_rel.setRange(0.26, 0.72)
        self.spin_pinch_rel.setSingleStep(0.02)
        self.spin_pinch_rel.setValue(float(pinch_cfg.get("index_release_ratio", 0.46)))
        gst_form.addRow("Pinch release ratio:", self.spin_pinch_rel)

        self.spin_drag_hold = QDoubleSpinBox()
        self.spin_drag_hold.setRange(0.12, 0.80)
        self.spin_drag_hold.setSingleStep(0.02)
        self.spin_drag_hold.setValue(float(pinch_cfg.get("drag_hold_s", 0.26)))
        gst_form.addRow("Drag hold delay (s):", self.spin_drag_hold)

        self.spin_scroll = QDoubleSpinBox()
        self.spin_scroll.setRange(5.0, 45.0)
        self.spin_scroll.setSingleStep(1.0)
        self.spin_scroll.setValue(float(scroll_cfg.get("vertical_sensitivity", 18.0)))
        gst_form.addRow("Scroll sensitivity:", self.spin_scroll)

        self.chk_natural_scroll = QCheckBox("Natural scroll direction")
        self.chk_natural_scroll.setChecked(bool(scroll_cfg.get("natural_direction", False)))
        gst_form.addRow("", self.chk_natural_scroll)

        self.zoom_mode_combo = QComboBox()
        for label, mode in (
            ("Auto (app-aware)", "shortcut"),
            ("Ctrl + Mouse Wheel", "ctrl_wheel"),
            ("Ctrl + Plus / Minus", "ctrl_plus_minus"),
            ("Windows Magnifier", "magnifier"),
        ):
            self.zoom_mode_combo.addItem(label, mode)
        z_idx = self.zoom_mode_combo.findData(str(zoom_cfg.get("mode", "shortcut")).lower())
        self.zoom_mode_combo.setCurrentIndex(max(0, z_idx))
        gst_form.addRow("Zoom mode:", self.zoom_mode_combo)

        self.chk_mag_fallback = QCheckBox("Use Windows Magnifier fallback for unknown apps")
        self.chk_mag_fallback.setChecked(bool(zoom_cfg.get("use_magnifier_fallback", False)))
        gst_form.addRow("", self.chk_mag_fallback)
        tabs.addTab(gst_tab, "Gestures")

        note = QLabel("All processing runs locally on your machine. No camera frames leave your device.")
        note.setObjectName("MutedText")
        root.addWidget(note)

        btns = QHBoxLayout()
        btns.addStretch()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton("Apply")
        btn_apply.setObjectName("PrimaryBtn")
        btn_apply.clicked.connect(self._apply)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_apply)
        root.addLayout(btns)

    def _apply(self) -> None:
        w, h = self.res_combo.currentData()
        mmode, midx = self.monitor_mode.currentData()
        cam_data = self.cam_combo.currentData()
        idx_act = float(self.spin_pinch_act.value())
        idx_rel = max(idx_act + 0.06, float(self.spin_pinch_rel.value()))
        mid_act = round(min(0.60, idx_act + 0.02), 3)
        mid_rel = round(max(mid_act + 0.06, min(0.76, idx_rel + 0.02)), 3)

        updates: dict = {
            "camera": {
                "device_index": 0 if cam_data is None else int(cam_data),
                "backend": self.backend_combo.currentText(),
                "width": int(w),
                "height": int(h),
                "fps": int(self.spin_fps_hint.value()),
                "mirror": self.chk_mirror.isChecked(),
                "preprocessing": {
                    "enabled": self.pre_mode.currentText() != "off",
                    "mode": self.pre_mode.currentText(),
                    "denoise": self.chk_denoise.isChecked(),
                    "sharpen": self.chk_sharpen.isChecked(),
                },
            },
            "tracking": {
                "dominant_hand": self.dom_hand.currentText(),
            },
            "cursor": {
                "mode": self.cursor_mode.currentText(),
                "monitor_mode": mmode,
                "monitor_index": int(midx),
                "sensitivity": float(self.spin_sens.value()),
                "dead_zone_px": float(self.spin_dead.value()),
                "smoothing": {
                    "min_cutoff": float(self.spin_cutoff.value()),
                    "beta": float(self.spin_beta.value()),
                },
            },
            "gestures": {
                "enabled": {
                    "hover_palm": self.chk_hover_palm.isChecked(),
                    "two_hand_trigger": self.chk_two_hand_trigger.isChecked(),
                },
                "hover_palm": {
                    "enabled": self.chk_hover_palm.isChecked(),
                    "pause_s": float(self.spin_hover_pause.value()),
                    "intent_delay_s": float(self.spin_hover_intent.value()),
                    "universal_palm_click": self.chk_universal_palm.isChecked(),
                },
                "two_hand_trigger": {
                    "enabled": self.chk_two_hand_trigger.isChecked(),
                },
                "pinch": {
                    "index_activate_ratio": idx_act,
                    "index_release_ratio": idx_rel,
                    "middle_activate_ratio": mid_act,
                    "middle_release_ratio": mid_rel,
                    "drag_hold_s": float(self.spin_drag_hold.value()),
                },
                "scroll": {
                    "vertical_sensitivity": float(self.spin_scroll.value()),
                    "natural_direction": self.chk_natural_scroll.isChecked(),
                },
                "zoom": {
                    "mode": str(self.zoom_mode_combo.currentData() or "shortcut"),
                    "use_magnifier_fallback": self.chk_mag_fallback.isChecked(),
                },
            },
        }

        # Apply optional camera preset using deep_merge so unrelated settings are preserved.
        cam_key = self.cam_preset.currentData()
        if cam_key:
            prof = load_camera_profiles().get(cam_key)
            if prof:
                preset_cam = {k: v for k, v in prof.items() if k != "display_name"}
                updates["camera"] = deep_merge(updates["camera"], preset_cam)

        # Apply optional gesture preset using deep_merge so unrelated settings are preserved.
        gst_key = self.gst_preset.currentData()
        if gst_key:
            prof = load_gesture_profiles().get(gst_key)
            if prof:
                if "gestures" in prof:
                    updates["gestures"] = deep_merge(updates["gestures"], prof["gestures"])
                if "cursor" in prof:
                    updates["cursor"] = deep_merge(updates["cursor"], prof["cursor"])

        self.runtime.update_settings(updates, persist=True)
        self.accept()
