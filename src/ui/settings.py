"""Settings dialog for camera, preprocessing, cursor mapping, smoothing, and presets."""

from __future__ import annotations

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
from ..config_loader import load_camera_profiles, load_gesture_profiles
from ..engine.runtime import AetherRuntime


class SettingsDialog(QDialog):
    """Configures AETHER runtime parameters live and applies them safely."""

    def __init__(self, runtime: AetherRuntime, parent=None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle("AETHER — Settings")
        self.setMinimumSize(520, 440)
        self._build_ui()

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

        # Camera tab
        cam_tab = QWidget()
        cam_form = QFormLayout(cam_tab)
        self.cam_combo = QComboBox()
        cams = enumerate_cameras(max_index=4, backend=str(cam_cfg.get("backend", "dshow")))
        if cams:
            for c in cams:
                self.cam_combo.addItem(c.name, c.index)
        else:
            self.cam_combo.addItem(f"Camera {cam_cfg.get('device_index', 0)}", int(cam_cfg.get("device_index", 0)))
        self.cam_combo.setCurrentIndex(max(0, self.cam_combo.findData(int(cam_cfg.get("device_index", 0)))))
        cam_form.addRow("Camera device:", self.cam_combo)

        self.cam_preset = QComboBox()
        self.cam_preset.addItem("(Keep custom)", "")
        for key, prof in load_camera_profiles().items():
            self.cam_preset.addItem(prof.get("display_name", key), key)
        cam_form.addRow("Camera preset:", self.cam_preset)

        self.res_combo = QComboBox()
        for label, w, h in (("640 × 480 (Low Latency)", 640, 480), ("1280 × 720 (HD)", 1280, 720)):
            self.res_combo.addItem(label, (w, h))
        cur_res = (int(cam_cfg.get("width", 640)), int(cam_cfg.get("height", 480)))
        self.res_combo.setCurrentIndex(1 if cur_res[0] >= 1280 else 0)
        cam_form.addRow("Resolution:", self.res_combo)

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

        self.chk_mag_fallback = QCheckBox("Use Windows Magnifier fallback for unknown apps")
        self.chk_mag_fallback.setChecked(bool(zoom_cfg.get("use_magnifier_fallback", False)))
        gst_form.addRow("", self.chk_mag_fallback)

        self.spin_fps_hint = QSpinBox()
        self.spin_fps_hint.setRange(15, 60)
        self.spin_fps_hint.setValue(int(cam_cfg.get("fps", 30)))
        cam_form.addRow("Target FPS:", self.spin_fps_hint)
        tabs.addTab(gst_tab, "Gestures")

        note = QLabel("All processing runs locally on your machine. No camera frames leave your device.")
        note.setStyleSheet("color: #7D95B0; font-size: 11px;")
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
        updates: dict = {
            "camera": {
                "device_index": int(self.cam_combo.currentData() or 0),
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
                "pinch": {
                    "index_activate_ratio": float(self.spin_pinch_act.value()),
                    "index_release_ratio": max(float(self.spin_pinch_act.value()) + 0.06, float(self.spin_pinch_rel.value())),
                    "drag_hold_s": float(self.spin_drag_hold.value()),
                },
                "scroll": {
                    "vertical_sensitivity": float(self.spin_scroll.value()),
                    "natural_direction": self.chk_natural_scroll.isChecked(),
                },
                "zoom": {
                    "use_magnifier_fallback": self.chk_mag_fallback.isChecked(),
                },
            },
        }

        # Apply optional camera preset override
        cam_key = self.cam_preset.currentData()
        if cam_key:
            prof = load_camera_profiles().get(cam_key)
            if prof:
                updates["camera"].update({k: v for k, v in prof.items() if k != "display_name"})

        # Apply optional gesture preset override
        gst_key = self.gst_preset.currentData()
        if gst_key:
            prof = load_gesture_profiles().get(gst_key)
            if prof:
                if "gestures" in prof:
                    updates["gestures"].update(prof["gestures"])
                if "cursor" in prof:
                    updates["cursor"].update(prof["cursor"])

        self.runtime.zoom_ctrl.use_magnifier_fallback = self.chk_mag_fallback.isChecked()
        self.runtime.update_settings(updates)
        self.accept()
