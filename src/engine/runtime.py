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
from ..config_loader import DEFAULT_CONFIG_PATH, clear_active_override, deep_merge, load_config, load_json, save_active_override, validate_config
from ..controllers.display import DisplayController
from ..controllers.hover_detector import HoverElementDetector, NO_HOVER_TARGET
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
    hover_pause_remaining_s: float = 0.0
    hover_target_name: str = ""
    hover_intent_progress: float = 0.0
    max_fps_mode: bool = False


class AetherRuntime:
    """Orchestrates all real-time AETHER subsystems with clean lifecycle management."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        mouse_controller: MouseController | None = None,
    ) -> None:
        self._state_lock = threading.RLock()
        self.config = validate_config(deep_merge(load_config(), config or {}))
        app_cfg = self.config.get("app", {})
        cam_cfg = self.config.get("camera", {})
        trk_cfg = self.config.get("tracking", {})
        cur_cfg = self.config.get("cursor", {})
        gst_cfg = self.config.get("gestures", {})
        saf_cfg = self.config.get("safety", {})

        self.simulation_mode = bool(app_cfg.get("simulation_mode", False))
        self.max_fps_mode = bool(app_cfg.get("max_fps_mode", False))
        self._saved_fps_settings: dict[str, Any] | None = None
        self._last_preview_ts = 0.0
        # Safety requirement: never send real OS input until user explicitly activates control mode.
        self._control_enabled = bool(app_cfg.get("start_active", False)) and not self.simulation_mode
        self._user_paused = False
        self._preview_enabled = True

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
        alg = str(smooth_cfg.get("algorithm", "one_euro")).lower()
        if alg != "one_euro":
            log.warning("Unsupported smoothing algorithm '%s'; falling back to 'one_euro'.", alg)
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
        self.hover_detector = HoverElementDetector(poll_interval_s=0.065)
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
            mode=str(zoom_cfg.get("mode", "shortcut")),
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
            on_watchdog_trip=self._handle_watchdog_trip,
        )
        self.auto_pause_on_loss_s = float(saf_cfg.get("auto_pause_on_tracking_loss_s", 3.0))
        self.suppress_clicks_on_low_quality = bool(saf_cfg.get("suppress_clicks_on_low_quality", True))

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: RuntimeSnapshot | None = None
        self._raw_tracking_callback: Callable[[TrackingResult], None] | None = None
        self._last_good_hand_ts = time.monotonic()
        self._last_overwritten_seen = 0
        if self.max_fps_mode:
            # Apply max-FPS bypass without overwriting the saved baseline prefs.
            self._saved_fps_settings = {
                "fps": int(cam_cfg.get("fps", 30)),
                "preprocessing": dict(cam_cfg.get("preprocessing", {})),
            }
            self.camera.fps = max(self.camera.fps, 60)
            self.preprocessor.update_config({**cam_cfg.get("preprocessing", {}), "enabled": False, "mode": "off"})

        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def control_enabled(self) -> bool:
        with self._state_lock:
            return self._control_enabled

    @property
    def is_paused(self) -> bool:
        with self._state_lock:
            return self._user_paused or self.gesture_engine.state == GestureState.PAUSED

    def set_preview_enabled(self, enabled: bool) -> None:
        """Skip expensive OpenCV HUD drawing while the dashboard is hidden in the tray."""
        self._preview_enabled = bool(enabled)

    def set_raw_tracking_callback(self, cb: Callable[[TrackingResult], None] | None) -> None:
        self._raw_tracking_callback = cb

    def _handle_watchdog_trip(self, elapsed: float) -> None:
        # Release immediately even if the pipeline thread currently holds _state_lock.
        self.dispatcher.release_all()
        if self._state_lock.acquire(blocking=False):
            try:
                self._user_paused = True
                self.gesture_engine.force_pause(time.monotonic())
            finally:
                self._state_lock.release()
        self.event_bus.publish("watchdog_trip", {"elapsed_s": elapsed})

    def start(self) -> None:
        """Start camera capture, landmark tracking, safety manager, and pipeline thread."""
        with self._state_lock:
            if self._running:
                return
            self._stop_event.clear()
            self._last_good_hand_ts = time.monotonic()
            self._running = True
        if not self.tracker.initialize():
            log.warning("Tracker failed to initialize: %s", self.tracker.init_error)
        if self._stop_event.is_set():
            self.tracker.close()
            return
        if not self.camera.start():
            log.warning("Camera failed to start: %s", self.camera.last_error)
        if self._stop_event.is_set():
            self.camera.stop()
            self.tracker.close()
            return
        self.safety.start()
        self.hover_detector.start()
        with self._state_lock:
            if self._stop_event.is_set():
                self.safety.stop()
                self.camera.stop()
                self.tracker.close()
                return
            self.safety.set_armed(self._control_enabled)
            self._thread = threading.Thread(target=self._pipeline_loop, name="AetherPipeline", daemon=True)
            self._thread.start()
        log.info(
            "AETHER runtime started (simulation=%s, control_enabled=%s).",
            self.simulation_mode,
            self.control_enabled,
        )

    def stop(self) -> None:
        """Cleanly stop pipeline, release all OS inputs, and free camera/model handles."""
        with self._state_lock:
            if not self._running and self._thread is None:
                return
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        self.dispatcher.set_control_enabled(False)
        self.dispatcher.release_all()
        self.hover_detector.stop()
        self.safety.stop()
        if thread is not None:
            thread.join(timeout=2.5)
        # Release once more after pipeline thread joins to guarantee no stale held input.
        self.dispatcher.release_all()
        self.camera.stop()
        self.tracker.close()
        log.info("AETHER runtime stopped cleanly.")

    def set_control_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            enabled = bool(enabled)
            if enabled:
                self.safety.clear_emergency()
                self._user_paused = False
                self._last_good_hand_ts = time.monotonic()
                self.gesture_engine.force_resume(time.monotonic())
            self._control_enabled = enabled
            self.dispatcher.set_control_enabled(enabled)
            self.safety.set_armed(enabled)
        self.event_bus.publish("control_state", {"enabled": enabled})
        log.info("OS control mode set to: %s", enabled)

    def set_simulation_mode(self, enabled: bool) -> None:
        with self._state_lock:
            enabled = bool(enabled)
            if enabled == self.simulation_mode:
                return
            self.dispatcher.release_all()
            # Safety: switching out of simulation mode returns safely to Standby.
            if not enabled and self._control_enabled:
                self._control_enabled = False
                self.dispatcher.set_control_enabled(False)
                self.safety.set_armed(False)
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

    def set_max_fps_mode(self, enabled: bool, persist: bool = True) -> None:
        """Toggle Maximum FPS Mode (MJPG 60 FPS target, bypass preprocessing, throttle HUD preview)."""
        enabled = bool(enabled)
        cam_kwargs: dict[str, Any] | None = None
        with self._state_lock:
            if enabled == self.max_fps_mode:
                return
            self.max_fps_mode = enabled
            self.config.setdefault("app", {})["max_fps_mode"] = enabled
            if enabled:
                cam_cfg = self.config.get("camera", {})
                self._saved_fps_settings = {
                    "fps": int(cam_cfg.get("fps", 30)),
                    "preprocessing": dict(cam_cfg.get("preprocessing", {})),
                }
                self.preprocessor.update_config({**self._saved_fps_settings["preprocessing"], "enabled": False, "mode": "off"})
                cam_kwargs = {"fps": max(60, int(cam_cfg.get("fps", 30)))}
            else:
                prev = self._saved_fps_settings or {}
                prev_fps = int(prev.get("fps", self.config.get("camera", {}).get("fps", 30)))
                prev_pre = dict(prev.get("preprocessing", self.config.get("camera", {}).get("preprocessing", {})))
                self.preprocessor.update_config(prev_pre)
                cam_kwargs = {"fps": prev_fps}
                self._saved_fps_settings = None

        if cam_kwargs is not None:
            self.camera.configure_device(**cam_kwargs)
        if persist:
            try:
                save_active_override({"app": {"max_fps_mode": enabled}})
            except Exception as exc:
                log.warning("Could not persist max_fps_mode: %s", exc)
        self.event_bus.publish("max_fps_mode", {"enabled": enabled})
        log.info("Maximum FPS mode set to: %s", enabled)

    def toggle_pause(self) -> None:
        now = time.monotonic()
        with self._state_lock:
            if self._user_paused or self.gesture_engine.state == GestureState.PAUSED:
                self._user_paused = False
                self._last_good_hand_ts = now
                acts = self.gesture_engine.force_resume(now)
                self.dispatcher.dispatch(acts)
                paused_now = False
                log.info("Gesture control resumed.")
            else:
                self._user_paused = True
                acts = self.gesture_engine.force_pause(now)
                self.dispatcher.dispatch(acts)
                self.dispatcher.release_all()
                paused_now = True
                log.info("Gesture control paused.")
        self.event_bus.publish("pause_state", {"paused": paused_now})

    def emergency_stop(self) -> None:
        with self._state_lock:
            self._control_enabled = False
            self._user_paused = True
            self.dispatcher.set_control_enabled(False)
            self.dispatcher.release_all()
            self.gesture_engine.force_pause(time.monotonic())
            self.safety.set_armed(False)
        self.event_bus.publish("emergency_stop", {})
        log.warning("Emergency stop executed — all inputs released and control disabled.")

    def apply_profile(self, profile: HandCalibrationProfile, persist: bool = False) -> None:
        override = profile.to_config_override()
        self.update_settings(override, persist=persist)
        log.info("Applied calibration profile '%s'.", profile.name)

    def reset_to_defaults(self, persist: bool = False) -> None:
        """Restore bundled default configuration settings safely."""
        defaults = validate_config(load_json(DEFAULT_CONFIG_PATH))
        self.update_settings(defaults, persist=False)
        if persist:
            clear_active_override()
        log.info("Restored default configuration.")

    def update_settings(self, updates: dict[str, Any], persist: bool = False) -> None:
        """Apply live dashboard settings safely without restarting."""
        cam_kwargs: dict[str, Any] | None = None
        with self._state_lock:
            self.config = validate_config(deep_merge(self.config, updates))
            if "cursor" in updates:
                c = self.config["cursor"]
                if "sensitivity" in updates["cursor"]:
                    self.mapper.sensitivity = float(c["sensitivity"])
                if "mode" in updates["cursor"]:
                    self.mapper.mode = str(c["mode"])
                    self.mapper.reset()
                if "monitor_mode" in updates["cursor"]:
                    self.mapper.monitor_mode = str(c["monitor_mode"])
                if "monitor_index" in updates["cursor"]:
                    self.mapper.monitor_index = int(c["monitor_index"])
                if "dead_zone_px" in updates["cursor"]:
                    self.mapper.dead_zone_px = float(c["dead_zone_px"])
                if "smoothing" in updates["cursor"]:
                    s = c["smoothing"]
                    self.mapper.filter.configure(
                        min_cutoff=s.get("min_cutoff"),
                        beta=s.get("beta"),
                        d_cutoff=s.get("d_cutoff"),
                    )
                if "active_region" in updates["cursor"]:
                    ar = c["active_region"]
                    self.mapper.active_region = ActiveRegion(
                        float(ar["x_min"]), float(ar["y_min"]), float(ar["x_max"]), float(ar["y_max"])
                    ).clamped()
            if "camera" in updates:
                cam_in = updates["camera"]
                cam_full = self.config["camera"]
                cam_kwargs = {
                    "device_index": cam_full["device_index"] if "device_index" in cam_in else None,
                    "backend": cam_full["backend"] if "backend" in cam_in else None,
                    "width": cam_full["width"] if "width" in cam_in else None,
                    "height": cam_full["height"] if "height" in cam_in else None,
                    "fps": cam_full["fps"] if "fps" in cam_in else None,
                    "mirror": cam_full["mirror"] if "mirror" in cam_in else None,
                    "auto_exposure": cam_full["auto_exposure"] if "auto_exposure" in cam_in else None,
                }
                if "mirror" in cam_in:
                    self.mapper.mirror = bool(cam_full["mirror"])
                if "preprocessing" in cam_in:
                    self.preprocessor.update_config(cam_full["preprocessing"])
            if "tracking" in updates:
                t = updates["tracking"]
                if "dominant_hand" in t:
                    self.gesture_engine.dominant_hand = str(t["dominant_hand"])
            if "gestures" in updates:
                g = updates["gestures"]
                self.gesture_engine.update_config(g)
                if "zoom" in g:
                    z = self.config["gestures"].get("zoom", {})
                    if "use_magnifier_fallback" in g["zoom"]:
                        self.zoom_ctrl.use_magnifier_fallback = bool(z.get("use_magnifier_fallback", False))
                    if "mode" in g["zoom"]:
                        self.zoom_ctrl.mode = str(z.get("mode", "shortcut")).lower()

        # Restarting the camera handle happens outside _state_lock so emergency stop never stalls.
        if cam_kwargs is not None and any(v is not None for v in cam_kwargs.values()):
            self.camera.configure_device(**cam_kwargs)

        if persist:
            try:
                save_active_override(updates)
            except Exception as exc:
                log.warning("Could not persist active settings override: %s", exc)

    def latest_snapshot(self) -> RuntimeSnapshot | None:
        with self._snapshot_lock:
            return self._latest_snapshot

    def _pipeline_loop(self) -> None:
        last_frame_id = -1
        last_roi_box: tuple[int, int, int, int] | None = None
        cached_perf_fps = 0.0

        while not self._stop_event.is_set():
            pkt = self.camera.get_latest(last_frame_id=last_frame_id, timeout=0.05)
            self.safety.heartbeat()

            if pkt is None:
                if not self.camera.is_connected:
                    self.dispatcher.release_all()
                    snap = RuntimeSnapshot(
                        timestamp=time.monotonic(),
                        preview_bgr=None,
                        state=GestureState.TRACKING_LOST,
                        gesture_label="Camera Disconnected",
                        control_enabled=self.control_enabled,
                        simulation_mode=self.simulation_mode,
                        paused=self.is_paused,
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
            overwritten_now = self.camera.overwritten_frames
            overwritten_delta = max(0, overwritten_now - self._last_overwritten_seen)
            self._last_overwritten_seen = overwritten_now
            if overwritten_delta:
                self.perf.record_dropped(overwritten_delta)
            self.perf.record_capture(pkt.timestamp, dropped=False)

            # Stage 1: Frame preprocessing (reuses last ROI box when roi_enabled=True)
            t_pre = time.perf_counter()
            proc_frame = self.preprocessor.process(pkt.frame_bgr, roi_box=last_roi_box)
            raw_brightness = self.preprocessor.last_brightness
            raw_sharpness = self.preprocessor.last_sharpness
            applied_ops = list(self.preprocessor.last_applied_ops)
            preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

            # Compute enhanced brightness only when FX modified the frame so low-light
            # recovery does not freeze controls while tracking remains confident.
            enhanced_brightness: float | None = None
            if applied_ops and proc_frame is not pkt.frame_bgr:
                step = 4 if max(proc_frame.shape[:2]) >= 640 else 2
                enhanced_brightness = float(np.mean(proc_frame[::step, ::step]))

            # Stage 2: Hand landmark inference
            tracking = self.tracker.process_frame(
                proc_frame,
                timestamp=pkt.timestamp,
                frame_id=pkt.frame_id,
                mirrored=pkt.mirrored,
            )
            inference_ms = tracking.inference_ms

            raw_cb = self._raw_tracking_callback
            if raw_cb is not None:
                try:
                    raw_cb(tracking)
                except Exception:
                    log.exception("raw_tracking_callback raised an exception.")

            # Stage 3: Quality monitoring (reuses brightness/sharpness from preprocessing)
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
            dropped_win, total_win = self.camera.recent_read_counts()
            quality = self.quality_monitor.evaluate_frame(
                pkt.frame_bgr,
                timestamp=pkt.timestamp,
                fps=cached_perf_fps if cached_perf_fps > 0 else None,
                dropped_frames=dropped_win,
                total_frames=total_win,
                tracking_confidence=avg_conf,
                temporal_consistency=avg_temp,
                hands_visible=len(tracking.hands),
                brightness=raw_brightness,
                sharpness=raw_sharpness,
                target_fps=float(self.camera.fps),
                enhanced_brightness=enhanced_brightness,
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

            # Stages 4 & 5: Gesture FSM + OS Input Dispatch under _state_lock so
            # emergency stop, pause, settings updates, and shutdown are strictly atomic.
            with self._state_lock:
                hover_on = (
                    self._control_enabled
                    and not self._user_paused
                    and self.gesture_engine.hover_palm_enabled
                    and self.gesture_engine.enabled.get("hover_palm", True)
                )
                self.hover_detector.set_active(hover_on)
                hover_target = self.hover_detector.current_target if hover_on else NO_HOVER_TARGET

                # Auto-pause after sustained tracking loss while actively controlling.
                if (
                    self._control_enabled
                    and not self._user_paused
                    and self.auto_pause_on_loss_s > 0
                    and (pkt.timestamp - self._last_good_hand_ts) > self.auto_pause_on_loss_s
                    and self.gesture_engine.state != GestureState.PAUSED
                ):
                    self.gesture_engine.force_pause(pkt.timestamp)

                t_ges = time.perf_counter()
                if self._user_paused:
                    self.gesture_engine.force_pause(pkt.timestamp)
                out = self.gesture_engine.process(
                    tracking,
                    quality_ok=quality_ok,
                    quality_warning=quality_warning,
                    allow_gesture_resume=not self._user_paused,
                    hover_target=hover_target,
                )
                gesture_ms = (time.perf_counter() - t_ges) * 1000.0

                t_dis = time.perf_counter()
                cursor_px = self.dispatcher.dispatch(out.actions)
                dispatch_ms = (time.perf_counter() - t_dis) * 1000.0
                if cursor_px is not None:
                    self.hover_detector.set_cursor_pos(cursor_px)

                control_enabled = self._control_enabled
                paused_state = self._user_paused or out.state == GestureState.PAUSED
                active_region = self.mapper.active_region
                dom_hand = self.gesture_engine.dominant_hand
                last_action = self.dispatcher.last_action_name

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
            cached_perf_fps = perf_after.fps

            # Stage 6: Prepare debug preview image only when visible (throttled in Max FPS mode).
            preview = None
            want_preview = self._preview_enabled
            if want_preview and self.max_fps_mode:
                if (done_ts - self._last_preview_ts) >= 0.12:
                    self._last_preview_ts = done_ts
                else:
                    want_preview = False
            if want_preview:
                preview = draw_debug_overlay(
                    proc_frame,
                    tracking.hands,
                    state_name=out.state.value,
                    gesture_label=out.gesture_label,
                    active_region=active_region,
                    quality_ok=quality.is_reliable,
                    quality_warnings=quality.warnings,
                    fps=perf_after.fps,
                    latency_ms=perf_after.end_to_end_median_ms,
                    roi_box=last_roi_box,
                    dominant_hand=dom_hand,
                )

            snap = RuntimeSnapshot(
                timestamp=done_ts,
                preview_bgr=preview,
                state=out.state,
                gesture_label=out.gesture_label,
                control_enabled=control_enabled,
                simulation_mode=self.simulation_mode,
                paused=paused_state,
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
                applied_ops=applied_ops,
                last_action=last_action,
                raw_tracking=tracking,
                hover_pause_remaining_s=out.hover_pause_remaining_s,
                hover_target_name=out.hover_target_name,
                hover_intent_progress=out.hover_intent_progress,
                max_fps_mode=self.max_fps_mode,
            )
            with self._snapshot_lock:
                self._latest_snapshot = snap

            self.safety.heartbeat(done_ts)
