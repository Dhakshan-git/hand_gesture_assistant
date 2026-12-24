"""Main multi-threaded AETHER runtime coordinating capture, tracking, FSM, dispatch, and safety."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..calibration.hand_profile import HandCalibrationProfile
from ..camera.capture import CameraCapture
from ..camera.preprocessing import FramePreprocessor
from ..camera.quality_monitor import CameraQualityMetrics, CameraQualityMonitor
from ..config_loader import deep_merge, load_config
from ..controllers.display import DisplayController
from ..controllers.keyboard import KeyboardController
from ..controllers.mouse import (
    MouseController,
    SendInputMouseController,
    SimulationMouseController,
)
from ..controllers.windows import WindowController
from ..controllers.zoom import ZoomController
from ..diagnostics.debug_view import draw_debug_overlay
from ..diagnostics.logger import get_logger
from ..diagnostics.performance import LatencySnapshot, PerformanceMonitor
from ..gestures.gesture_engine import GestureEngine
from ..gestures.gesture_state import GestureState
from ..mathematics.coordinate_mapping import ActiveRegion, CoordinateMapper
from ..tracking.hand_tracker import HandTracker
from ..tracking.landmark_model import TrackingResult
from .action_dispatcher import ActionDispatcher
from .event_bus import EventBus
from .safety_manager import SafetyManager

log = get_logger("engine.runtime")


@dataclass(slots=True)
class RuntimeSnapshot:
    """Thread-safe immutable-style telemetry bundle consumed by Dashboard & Overlay."""

    timestamp: float
    preview_bgr: np.ndarray | None
    state: GestureState
    gesture_label: str
    control_enabled: bool
    simulation_mode: bool
    paused: bool
    emergency_stopped: bool
    camera_connected: bool
    camera_error: str
    tracker_error: str
    cursor_px: tuple[int, int] | None
    pinch_ratio: float | None
    middle_pinch_ratio: float | None
    mouse_button_held: bool
    hands_visible: int
    confidence: float
    quality: CameraQualityMetrics
    perf: LatencySnapshot
    applied_ops: list[str] = field(default_factory=list)
    last_action: str = ""
    raw_tracking: TrackingResult | None = None


class AetherRuntime:
    """Orchestrates all real-time AETHER subsystems with clean lifecycle management."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        mouse_controller: MouseController | None = None,
    ) -> None:
        self.config = deep_merge(load_config(), config or {})
        app_cfg = self.config.get("app", {})
        cam_cfg = self.config.get("camera", {})
        trk_cfg = self.config.get("tracking", {})
        cur_cfg = self.config.get("cursor", {})
        gst_cfg = self.config.get("gestures", {})
        saf_cfg = self.config.get("safety", {})

        self.simulation_mode = bool(app_cfg.get("simulation_mode", False))
        # Safety requirement: never send real OS input until user explicitly activates control mode.
        self._control_enabled = bool(app_cfg.get("start_active", False)) and not self.simulation_mode
        self._user_paused = False

        self.event_bus = EventBus()
        self.display = DisplayController()
        self.perf = PerformanceMonitor(window_size=90)

        self.camera = CameraCapture(
            device_index=int(cam_cfg.get("device_index", 0)),
            backend=str(cam_cfg.get("backend", "dshow")),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
            mirror=bool(cam_cfg.get("mirror", True)),
            buffer_size=int(cam_cfg.get("buffer_size", 1)),
            auto_exposure=bool(cam_cfg.get("auto_exposure", True)),
        )
        self.preprocessor = FramePreprocessor(cam_cfg.get("preprocessing", {}))
        self.quality_monitor = CameraQualityMonitor(cam_cfg.get("quality", {}))
        self.tracker = HandTracker(trk_cfg, scale_mode=str(gst_cfg.get("scale_reference", "hybrid")))
        self.gesture_engine = GestureEngine({
            "dominant_hand": trk_cfg.get("dominant_hand", "Right"),
            "gestures": gst_cfg,
        })

        smooth_cfg = cur_cfg.get("smoothing", {})
        ar_cfg = cur_cfg.get("active_region", {})
        self.mapper = CoordinateMapper(
            monitors=self.display.monitors,
            monitor_mode=str(cur_cfg.get("monitor_mode", "primary")),
            monitor_index=int(cur_cfg.get("monitor_index", 0)),
            active_region=ActiveRegion(
                x_min=float(ar_cfg.get("x_min", 0.14)),
                y_min=float(ar_cfg.get("y_min", 0.14)),
                x_max=float(ar_cfg.get("x_max", 0.86)),
                y_max=float(ar_cfg.get("y_max", 0.86)),
            ),
            mirror=bool(cam_cfg.get("mirror", True)),
            mode=str(cur_cfg.get("mode", "absolute")),
            sensitivity=float(cur_cfg.get("sensitivity", 1.0)),
            relative_gain=float(cur_cfg.get("relative_gain", 1.8)),
            acceleration=float(cur_cfg.get("acceleration", 0.25)),
            dead_zone_px=float(cur_cfg.get("dead_zone_px", 1.6)),
            precision_mode_speed_px_s=float(cur_cfg.get("precision_mode_speed_px_s", 90.0)),
            precision_mode_gain=float(cur_cfg.get("precision_mode_gain", 0.55)),
            edge_overscan=float(cur_cfg.get("edge_overscan", 0.03)),
            min_cutoff=float(smooth_cfg.get("min_cutoff", 1.1)),
            beta=float(smooth_cfg.get("beta", 0.045)),
            d_cutoff=float(smooth_cfg.get("d_cutoff", 1.0)),
            pinch_anchor_history_s=float(cur_cfg.get("pinch_anchor_history_s", 0.14)),
            pinch_freeze_s=float(cur_cfg.get("pinch_freeze_s", 0.11)),
        )

        if mouse_controller is not None:
            self.mouse = mouse_controller
        elif self.simulation_mode:
            self.mouse = SimulationMouseController()
        else:
            self.mouse = SendInputMouseController()

        self.keyboard = KeyboardController(simulation=self.simulation_mode)
        win_cfg = gst_cfg.get("window", {})
        self.windows = WindowController(
            display=self.display,
            simulation=self.simulation_mode,
            snap_edge_px=int(win_cfg.get("snap_edge_px", 28)),
            min_width=int(win_cfg.get("min_width", 260)),
            min_height=int(win_cfg.get("min_height", 180)),
        )
        zoom_cfg = gst_cfg.get("zoom", {})
        self.zoom_ctrl = ZoomController(
            keyboard=self.keyboard,
            mouse=self.mouse,
            use_magnifier_fallback=bool(zoom_cfg.get("use_magnifier_fallback", False)),
            simulation=self.simulation_mode,
        )
        self.dispatcher = ActionDispatcher(
            mapper=self.mapper,
            mouse=self.mouse,
            keyboard=self.keyboard,
            windows=self.windows,
            zoom=self.zoom_ctrl,
            control_enabled=self._control_enabled,
            simulation_mode=self.simulation_mode,
        )

        self.safety = SafetyManager(
            emergency_hotkey=str(saf_cfg.get("emergency_hotkey", "<ctrl>+<alt>+<esc>")),
            toggle_pause_hotkey=str(saf_cfg.get("toggle_pause_hotkey", "<ctrl>+<alt>+p")),
            watchdog_timeout_s=float(saf_cfg.get("watchdog_timeout_s", 0.75)),
            on_emergency_stop=self.emergency_stop,
            on_toggle_pause=self.toggle_pause,
            on_watchdog_trip=lambda elapsed: self.dispatcher.release_all(),
        )
        self.auto_pause_on_loss_s = float(saf_cfg.get("auto_pause_on_tracking_loss_s", 3.0))
        self.suppress_clicks_on_low_quality = bool(saf_cfg.get("suppress_clicks_on_low_quality", True))

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: RuntimeSnapshot | None = None
        self._raw_tracking_callback: Callable[[TrackingResult], None] | None = None
        self._last_good_hand_ts = time.monotonic()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def control_enabled(self) -> bool:
        return self._control_enabled

    @property
    def is_paused(self) -> bool:
        return self._user_paused or self.gesture_engine.state == GestureState.PAUSED

    def set_raw_tracking_callback(self, cb: Callable[[TrackingResult], None] | None) -> None:
        self._raw_tracking_callback = cb

    def start(self) -> None:
        """Start camera capture, landmark tracking, safety manager, and pipeline thread."""
        if self._running:
            return
        self._stop_event.clear()
        self.tracker.initialize()
        self.camera.start()
        self.safety.start()
        self.safety.set_armed(self._control_enabled)
        self._running = True
        self._thread = threading.Thread(target=self._pipeline_loop, name="AetherPipeline", daemon=True)
        self._thread.start()
        log.info("AETHER runtime started (simulation=%s, control_enabled=%s).", self.simulation_mode, self._control_enabled)

    def stop(self) -> None:
        """Cleanly stop pipeline, release all OS inputs, and free camera/model handles."""
        self._running = False
        self._stop_event.set()
        self.dispatcher.release_all()
        self.safety.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self.camera.stop()
        self.tracker.close()
        log.info("AETHER runtime stopped cleanly.")

    def set_control_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled:
            self.safety.clear_emergency()
            self._user_paused = False
            self.gesture_engine.force_resume(time.monotonic())
        self._control_enabled = enabled
        self.dispatcher.set_control_enabled(enabled)
        self.safety.set_armed(enabled)
        self.event_bus.publish("control_state", {"enabled": enabled})
        log.info("OS control mode set to: %s", enabled)

    def set_simulation_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.simulation_mode:
            return
        self.dispatcher.release_all()
        self.simulation_mode = enabled
        self.mouse = SimulationMouseController() if enabled else SendInputMouseController()
        self.keyboard.simulation = enabled
        self.windows.simulation = enabled
        self.zoom_ctrl.simulation = enabled
        self.zoom_ctrl.mouse = self.mouse
        self.dispatcher.mouse = self.mouse
        self.dispatcher.simulation_mode = enabled
        self.event_bus.publish("simulation_mode", {"enabled": enabled})
        log.info("Simulation mode set to: %s", enabled)

    def toggle_pause(self) -> None:
        now = time.monotonic()
        if self._user_paused or self.gesture_engine.state == GestureState.PAUSED:
            self._user_paused = False
            acts = self.gesture_engine.force_resume(now)
            self.dispatcher.dispatch(acts)
            log.info("Gesture control resumed.")
        else:
            self._user_paused = True
            acts = self.gesture_engine.force_pause(now)
            self.dispatcher.dispatch(acts)
            self.dispatcher.release_all()
            log.info("Gesture control paused.")
        self.event_bus.publish("pause_state", {"paused": self._user_paused})

    def emergency_stop(self) -> None:
        self._control_enabled = False
        self._user_paused = True
        self.dispatcher.set_control_enabled(False)
        self.dispatcher.release_all()
        self.gesture_engine.force_pause(time.monotonic())
        self.safety.set_armed(False)
        self.event_bus.publish("emergency_stop", {})
        log.warning("Emergency stop executed — all inputs released and control disabled.")

    def apply_profile(self, profile: HandCalibrationProfile) -> None:
        override = profile.to_config_override()
        self.config = deep_merge(self.config, override)
        self.gesture_engine.update_config({
            "dominant_hand": profile.dominant_hand,
            "gestures": override.get("gestures", {}),
        })
        self.mapper.active_region = ActiveRegion(**profile.active_region).clamped()
        self.mapper.sensitivity = profile.preferred_sensitivity
        self.mapper.filter.configure(
            min_cutoff=profile.preferred_min_cutoff,
            beta=profile.preferred_beta,
        )
        self.camera.configure_device(device_index=profile.camera_index)
        log.info("Applied calibration profile '%s'.", profile.name)

    def update_settings(self, updates: dict[str, Any]) -> None:
        """Apply live dashboard settings safely without restarting."""
        self.config = deep_merge(self.config, updates)
        if "cursor" in updates:
            c = updates["cursor"]
            if "sensitivity" in c:
                self.mapper.sensitivity = float(c["sensitivity"])
            if "mode" in c:
                self.mapper.mode = str(c["mode"])
            if "monitor_mode" in c:
                self.mapper.monitor_mode = str(c["monitor_mode"])
            if "monitor_index" in c:
                self.mapper.monitor_index = int(c["monitor_index"])
            if "dead_zone_px" in c:
                self.mapper.dead_zone_px = float(c["dead_zone_px"])
            if "smoothing" in c:
                s = c["smoothing"]
                self.mapper.filter.configure(
                    min_cutoff=s.get("min_cutoff"),
                    beta=s.get("beta"),
                    d_cutoff=s.get("d_cutoff"),
                )
            if "active_region" in c:
                ar = self.config["cursor"]["active_region"]
                self.mapper.active_region = ActiveRegion(
                    float(ar["x_min"]), float(ar["y_min"]), float(ar["x_max"]), float(ar["y_max"])
                ).clamped()
        if "camera" in updates:
            cam = updates["camera"]
            self.camera.configure_device(
                device_index=cam.get("device_index"),
                width=cam.get("width"),
                height=cam.get("height"),
                fps=cam.get("fps"),
                mirror=cam.get("mirror"),
            )
            if "mirror" in cam:
                self.mapper.mirror = bool(cam["mirror"])
            if "preprocessing" in cam:
                self.preprocessor.update_config(self.config["camera"]["preprocessing"])
        if "tracking" in updates:
            t = updates["tracking"]
            if "dominant_hand" in t:
                self.gesture_engine.dominant_hand = str(t["dominant_hand"])
        if "gestures" in updates:
            self.gesture_engine.update_config(updates["gestures"])

    def latest_snapshot(self) -> RuntimeSnapshot | None:
        with self._snapshot_lock:
            return self._latest_snapshot

    def _pipeline_loop(self) -> None:
        last_frame_id = -1
        last_roi_box: tuple[int, int, int, int] | None = None

        while not self._stop_event.is_set():
            pkt = self.camera.get_latest(last_frame_id=last_frame_id, timeout=0.05)
            self.safety.heartbeat()

            if pkt is None:
                # Publish idle camera-disconnected snapshot periodically
                if not self.camera.is_connected:
                    self.dispatcher.release_all()
                    snap = RuntimeSnapshot(
                        timestamp=time.monotonic(),
                        preview_bgr=None,
                        state=GestureState.TRACKING_LOST,
                        gesture_label="Camera Disconnected",
                        control_enabled=self._control_enabled,
                        simulation_mode=self.simulation_mode,
                        paused=self._user_paused,
                        emergency_stopped=self.safety.emergency_triggered,
                        camera_connected=False,
                        camera_error=self.camera.last_error,
                        tracker_error=self.tracker.init_error,
                        cursor_px=self.dispatcher.last_cursor_px,
                        pinch_ratio=None,
                        middle_pinch_ratio=None,
                        mouse_button_held=False,
                        hands_visible=0,
                        confidence=0.0,
                        quality=CameraQualityMetrics(is_reliable=False, warnings=["No camera signal"]),
                        perf=self.perf.snapshot(),
                    )
                    with self._snapshot_lock:
                        self._latest_snapshot = snap
                continue

            last_frame_id = pkt.frame_id
            self.perf.record_capture(pkt.timestamp, dropped=False)

            # Stage 1: Frame preprocessing
            t_pre = time.perf_counter()
            proc_frame = self.preprocessor.process(pkt.frame_bgr)
            preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

            # Stage 2: Hand landmark inference
            tracking = self.tracker.process_frame(
                proc_frame,
                timestamp=pkt.timestamp,
                frame_id=pkt.frame_id,
                mirrored=pkt.mirrored,
            )
            inference_ms = tracking.inference_ms

            if self._raw_tracking_callback is not None:
                try:
                    self._raw_tracking_callback(tracking)
                except Exception:
                    pass

            # Stage 3: Quality monitoring
            avg_conf = (
                sum(h.confidence for h in tracking.hands) / len(tracking.hands)
                if tracking.hands
                else 0.0
            )
            avg_temp = (
                sum(h.temporal_consistency for h in tracking.hands) / len(tracking.hands)
                if tracking.hands
                else 1.0
            )
            perf_snap = self.perf.snapshot()
            quality = self.quality_monitor.evaluate_frame(
                pkt.frame_bgr,
                timestamp=pkt.timestamp,
                fps=perf_snap.fps if perf_snap.fps > 0 else None,
                dropped_frames=self.camera.dropped_reads,
                total_frames=max(1, pkt.frame_id),
                tracking_confidence=avg_conf,
                temporal_consistency=avg_temp,
                hands_visible=len(tracking.hands),
            )
            quality_ok = quality.is_reliable if self.suppress_clicks_on_low_quality else True
            quality_warning = quality.warnings[0] if quality.warnings else ""

            if tracking.hands:
                self._last_good_hand_ts = pkt.timestamp
                if self.preprocessor.roi_enabled:
                    last_roi_box = self.preprocessor.compute_roi(
                        tracking.hands[0].landmarks,
                        pkt.width,
                        pkt.height,
                        self.preprocessor.roi_padding,
                    )
                else:
                    last_roi_box = None
            else:
                last_roi_box = None

            # Auto-pause if hands vanish for an extended interval while actively controlling
            if (
                self._control_enabled
                and not self._user_paused
                and self.auto_pause_on_loss_s > 0
                and (pkt.timestamp - self._last_good_hand_ts) > self.auto_pause_on_loss_s
                and self.gesture_engine.state not in (GestureState.PAUSED, GestureState.TRACKING_LOST)
            ):
                self.gesture_engine.force_pause(pkt.timestamp)

            # Stage 4: Gesture FSM evaluation
            t_ges = time.perf_counter()
            if self._user_paused:
                self.gesture_engine.force_pause(pkt.timestamp)
            out = self.gesture_engine.process(
                tracking,
                quality_ok=quality_ok,
                quality_warning=quality_warning,
            )
            gesture_ms = (time.perf_counter() - t_ges) * 1000.0

            # Stage 5: OS Input Dispatch
            t_dis = time.perf_counter()
            cursor_px = self.dispatcher.dispatch(out.actions)
            dispatch_ms = (time.perf_counter() - t_dis) * 1000.0

            done_ts = time.monotonic()
            self.perf.record_pipeline(
                capture_timestamp=pkt.timestamp,
                preprocess_ms=preprocess_ms,
                inference_ms=inference_ms,
                gesture_ms=gesture_ms,
                dispatch_ms=dispatch_ms,
                done_timestamp=done_ts,
            )
            perf_after = self.perf.snapshot()

            # Stage 6: Prepare debug preview image (kept decoupled from input dispatch)
            preview = draw_debug_overlay(
                proc_frame,
                tracking.hands,
                state_name=out.state.value,
                gesture_label=out.gesture_label,
                active_region=self.mapper.active_region,
                quality_ok=quality.is_reliable,
                quality_warnings=quality.warnings,
                fps=perf_after.fps,
                latency_ms=perf_after.end_to_end_median_ms,
                roi_box=last_roi_box,
                dominant_hand=self.gesture_engine.dominant_hand,
            )

            snap = RuntimeSnapshot(
                timestamp=done_ts,
                preview_bgr=preview,
                state=out.state,
                gesture_label=out.gesture_label,
                control_enabled=self._control_enabled,
                simulation_mode=self.simulation_mode,
                paused=self.is_paused,
                emergency_stopped=self.safety.emergency_triggered,
                camera_connected=self.camera.is_connected,
                camera_error=self.camera.last_error,
                tracker_error=self.tracker.init_error,
                cursor_px=cursor_px,
                pinch_ratio=out.pinch_ratio,
                middle_pinch_ratio=out.middle_pinch_ratio,
                mouse_button_held=out.mouse_button_held,
                hands_visible=len(tracking.hands),
                confidence=out.confidence,
                quality=quality,
                perf=perf_after,
                applied_ops=list(self.preprocessor.last_applied_ops),
                last_action=self.dispatcher.last_action_name,
                raw_tracking=tracking,
            )
            with self._snapshot_lock:
                self._latest_snapshot = snap

            self.safety.heartbeat(done_ts)
