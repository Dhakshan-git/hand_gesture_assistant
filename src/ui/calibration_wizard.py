"""Interactive 8-step hand calibration wizard dialog."""

from __future__ import annotations

import threading

import cv2
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from ..calibration.calibrator import CalibrationSession, CalibrationStep
from ..calibration.hand_profile import HandCalibrationProfile
from ..calibration.profile_manager import ProfileManager
from ..camera.capture import enumerate_cameras
from ..engine.runtime import AetherRuntime

_STEPS: list[tuple[CalibrationStep, str, str, int]] = [
    (
        CalibrationStep.CAMERA_SELECT,
        "1 / 8  Select Webcam",
        "Choose the webcam you want AETHER to use and give this profile a name.",
        0,
    ),
    (
        CalibrationStep.DOMINANT_HAND,
        "2 / 8  Dominant Hand",
        "Select your preferred pointing hand. Both hands remain supported for zoom and windows.",
        0,
    ),
    (
        CalibrationStep.OPEN_PALM,
        "3 / 8  Open Palm Baseline",
        "Hold an open palm comfortably in front of the camera so AETHER can measure your hand scale and natural jitter.",
        35,
    ),
    (
        CalibrationStep.PINCH_SAMPLES,
        "4 / 8  Pinch Calibration",
        "Perform 4–5 natural thumb-index pinches and releases at a comfortable pace.",
        45,
    ),
    (
        CalibrationStep.SCROLL_SAMPLE,
        "5 / 8  Scrolling Gesture",
        "Extend your index and middle fingers together and move smoothly up and down.",
        30,
    ),
    (
        CalibrationStep.ZOOM_SAMPLE,
        "6 / 8  Two-Handed Zoom",
        "Pinch with BOTH hands and slowly spread them apart and bring them closer.",
        30,
    ),
    (
        CalibrationStep.ACTIVE_REGION,
        "7 / 8  Comfortable Reach Area",
        "Move your index finger gently around the comfortable rectangle you want mapped to the screen edges.",
        50,
    ),
    (
        CalibrationStep.PRECISION_TEST,
        "8 / 8  Review & Save",
        "Calibration complete! Review your estimated parameters below and click Save Profile.",
        0,
    ),
]


class CalibrationWizard(QDialog):
    """Guides users through hand geometry calibration and persists local JSON profiles."""

    _cameras_found = Signal(list)

    def __init__(self, runtime: AetherRuntime, profile_manager: ProfileManager, parent=None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.profile_manager = profile_manager
        self._initial_camera_index = runtime.camera.device_index
        self._last_frame_id = -1
        self.session = CalibrationSession(
            dominant_hand=runtime.gesture_engine.dominant_hand,
            camera_index=self._initial_camera_index,
        )
        self.step_idx = 0
        self.saved_profile: HandCalibrationProfile | None = None

        self.setWindowTitle("AETHER — Hand Calibration Wizard")
        self.setMinimumSize(760, 560)
        self._cameras_found.connect(self._on_cameras_found)
        self._build_ui()
        if runtime.control_enabled:
            runtime.set_control_enabled(False)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)
        self._render_step()
        self._start_camera_probe()

    def _start_camera_probe(self) -> None:
        active_idx = self._initial_camera_index
        backend = self.runtime.camera.backend

        def _worker() -> None:
            cams = enumerate_cameras(max_index=4, backend=backend, skip_indices={active_idx})
            self._cameras_found.emit([(c.index, c.name) for c in cams])

        threading.Thread(target=_worker, name="AetherCalCamProbe", daemon=True).start()

    def _on_cameras_found(self, found: list) -> None:
        try:
            existing = {self.cam_combo.itemData(i) for i in range(self.cam_combo.count())}
            for idx, name in found:
                if idx not in existing:
                    self.cam_combo.addItem(name, idx)
        except RuntimeError:
            pass

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 17px; font-weight: 600; color: #FAFAFA;")
        self.lbl_desc = QLabel()
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet("color: #A1A1AA; font-size: 12px;")
        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_desc)

        self.preview = QLabel("Waiting for camera preview...")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(290)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview.setStyleSheet(
            "background-color: #09090B; border: 1px solid #26262B; border-radius: 10px; color: #71717A;"
        )
        layout.addWidget(self.preview, stretch=1)

        # Controls specific to setup steps
        self.form_widget = QFormLayout()
        self.name_edit = QLineEdit(self.session.profile_name)
        self.cam_combo = QComboBox()
        self.cam_combo.addItem(
            f"Camera {self._initial_camera_index} (Current)",
            self._initial_camera_index,
        )
        self.hand_combo = QComboBox()
        self.hand_combo.addItems(["Right", "Left"])
        self.hand_combo.setCurrentText(self.session.dominant_hand)

        self.lbl_name_row = QLabel("Profile name:")
        self.lbl_cam_row = QLabel("Webcam:")
        self.lbl_hand_row = QLabel("Dominant hand:")
        self.form_widget.addRow(self.lbl_name_row, self.name_edit)
        self.form_widget.addRow(self.lbl_cam_row, self.cam_combo)
        self.form_widget.addRow(self.lbl_hand_row, self.hand_combo)
        layout.addLayout(self.form_widget)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)

        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setStyleSheet("color: #60A5FA; font-size: 12px; font-weight: 500;")
        layout.addWidget(self.lbl_status)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet(
            "background-color: #17171A; border: 1px solid #26262B; border-radius: 8px;"
            "padding: 10px; color: #E4E4E7; font-family: 'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace; font-size: 11px;"
        )
        self.lbl_summary.setVisible(False)
        layout.addWidget(self.lbl_summary)

        btns = QHBoxLayout()
        self.btn_skip = QPushButton("Skip & Use Defaults")
        self.btn_skip.clicked.connect(self.reject)
        self.btn_back = QPushButton("Back")
        self.btn_back.clicked.connect(self._go_back)
        self.btn_next = QPushButton("Next")
        self.btn_next.setObjectName("PrimaryBtn")
        self.btn_next.clicked.connect(self._go_next)
        btns.addWidget(self.btn_skip)
        btns.addStretch()
        btns.addWidget(self.btn_back)
        btns.addWidget(self.btn_next)
        layout.addLayout(btns)

    def _render_step(self) -> None:
        step, title, desc, target = _STEPS[self.step_idx]
        self.session.step = step
        self.lbl_title.setText(title)
        self.lbl_desc.setText(desc)
        self.btn_back.setEnabled(self.step_idx > 0)

        is_cam = step == CalibrationStep.CAMERA_SELECT
        is_hand = step == CalibrationStep.DOMINANT_HAND
        is_end = step == CalibrationStep.PRECISION_TEST

        self.lbl_name_row.setVisible(is_cam)
        self.name_edit.setVisible(is_cam)
        self.lbl_cam_row.setVisible(is_cam)
        self.cam_combo.setVisible(is_cam)
        self.lbl_hand_row.setVisible(is_hand)
        self.hand_combo.setVisible(is_hand)
        self.progress.setVisible(target > 0)
        self.lbl_summary.setVisible(is_end)

        if target > 0:
            self.progress.setValue(0)
            self.lbl_status.setText("Capturing samples...")
        elif is_end:
            prof = self.session.build_profile()
            self.lbl_summary.setText(
                f"Profile: {prof.name}  |  Dominant Hand: {prof.dominant_hand}\n"
                f"Hand Scale Reference: {prof.hand_scale_ref:.4f}  |  Natural Jitter: {prof.natural_jitter_norm:.5f}\n"
                f"Pinch Activate / Release: {prof.pinch_activate_ratio:.3f} / {prof.pinch_release_ratio:.3f}\n"
                f"One Euro Filter: min_cutoff={prof.preferred_min_cutoff:.2f}, beta={prof.preferred_beta:.3f}\n"
                f"Active Region: x=[{prof.active_region['x_min']:.2f}, {prof.active_region['x_max']:.2f}], "
                f"y=[{prof.active_region['y_min']:.2f}, {prof.active_region['y_max']:.2f}]"
            )
            self.lbl_status.setText("Review parameters above and click Save Profile.")
        else:
            self.lbl_status.setText("Click Next when ready.")

        self.btn_next.setText("Save Profile" if is_end else "Next")

    def _go_back(self) -> None:
        if self.step_idx > 0:
            self.step_idx -= 1
            self._render_step()

    def _go_next(self) -> None:
        step = _STEPS[self.step_idx][0]
        if step == CalibrationStep.CAMERA_SELECT:
            self.session.profile_name = self.name_edit.text().strip() or "My Hand"
            cam_idx = self.cam_combo.currentData()
            if cam_idx is not None:
                self.session.camera_index = int(cam_idx)
                self.runtime.camera.configure_device(device_index=int(cam_idx))
        elif step == CalibrationStep.DOMINANT_HAND:
            self.session.dominant_hand = self.hand_combo.currentText()
        elif step == CalibrationStep.PRECISION_TEST:
            profile = self.session.build_profile()
            self.session.step = CalibrationStep.COMPLETE
            self.profile_manager.save(profile)
            self.runtime.apply_profile(profile, persist=True)
            self.saved_profile = profile
            self.accept()
            return

        if self.step_idx < len(_STEPS) - 1:
            self.step_idx += 1
            self._render_step()

    def _tick(self) -> None:
        snap = self.runtime.latest_snapshot()
        if snap is None:
            return
        if snap.preview_bgr is not None:
            rgb = cv2.cvtColor(snap.preview_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img).scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview.setPixmap(pix)

        step, _, _, target = _STEPS[self.step_idx]
        if target > 0 and snap.raw_tracking is not None:
            # Skip duplicate polled frames so jitter estimation reflects real camera updates.
            if snap.raw_tracking.frame_id == self._last_frame_id:
                return
            self._last_frame_id = snap.raw_tracking.frame_id
            msg = self.session.ingest(snap.raw_tracking)
            self.lbl_status.setText(msg)
            count = {
                CalibrationStep.OPEN_PALM: len(self.session.palm_scales),
                CalibrationStep.PINCH_SAMPLES: len(self.session.closed_pinch_ratios),
                CalibrationStep.SCROLL_SAMPLE: len(self.session.scroll_velocities),
                CalibrationStep.ZOOM_SAMPLE: len(self.session.zoom_spans),
                CalibrationStep.ACTIVE_REGION: len(self.session.region_points),
            }.get(step, 0)
            self.progress.setValue(min(100, int(100 * count / target)))
            if count >= target and self.step_idx < len(_STEPS) - 1:
                self.step_idx += 1
                self._render_step()

    def _restore_camera_if_changed(self) -> None:
        if self.runtime.camera.device_index != self._initial_camera_index:
            self.runtime.camera.configure_device(device_index=self._initial_camera_index)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self.saved_profile is None:
            self._restore_camera_if_changed()
        super().closeEvent(event)

    def reject(self) -> None:
        self._timer.stop()
        self._restore_camera_if_changed()
        super().reject()

    def accept(self) -> None:
        self._timer.stop()
        super().accept()
