"""MediaPipe Hand Landmarker Tasks API wrapper.

Uses the modern ``mediapipe.tasks.python.vision.HandLandmarker`` API (never the
deprecated ``mp.solutions.hands`` API).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config_loader import resolve_path
from ..diagnostics.logger import get_logger
from ..mathematics.normalization import normalize_hand
from .confidence import ConfidenceEvaluator
from .hand_identity import HandIdentityTracker
from .landmark_model import HandDetection, TrackingResult

log = get_logger("tracking.hand_tracker")


class HandTracker:
    """Real-time hand landmark detector backed by MediaPipe HandLandmarker."""

    def __init__(self, config: dict[str, Any] | None = None, scale_mode: str = "hybrid") -> None:
        cfg = config or {}
        self.model_path = resolve_path(cfg.get("model_path", "models/hand_landmarker.task"))
        self.num_hands = int(cfg.get("num_hands", 2))
        self.min_hand_detection_confidence = float(cfg.get("min_hand_detection_confidence", 0.55))
        self.min_hand_presence_confidence = float(cfg.get("min_hand_presence_confidence", 0.55))
        self.min_tracking_confidence = float(cfg.get("min_tracking_confidence", 0.50))
        self.running_mode_name = str(cfg.get("running_mode", "VIDEO")).upper()
        self.delegate_name = str(cfg.get("delegate", "CPU")).upper()
        self.scale_mode = str(scale_mode)

        self._identity = HandIdentityTracker(
            max_lost_ms=float(cfg.get("max_hand_lost_ms", 220.0))
        )
        self._confidence = ConfidenceEvaluator(
            min_composite_confidence=float(cfg.get("min_composite_confidence", 0.48)),
            max_landmark_jump=float(cfg.get("max_landmark_jump", 0.38)),
        )
        self._landmarker = None
        self._mp = None
        self._last_timestamp_ms = -1
        self._initialized = False
        self._init_error = ""

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def init_error(self) -> str:
        return self._init_error

    def initialize(self) -> bool:
        """Load the MediaPipe HandLandmarker model and initialize Tasks runtime."""
        if self._initialized:
            return True

        if not Path(self.model_path).exists():
            self._init_error = (
                f"Model file not found: {self.model_path}. "
                "Run `python scripts/download_model.py` to download the official model."
            )
            log.error(self._init_error)
            return False

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=(
                    mp_python.BaseOptions.Delegate.GPU
                    if self.delegate_name == "GPU"
                    else mp_python.BaseOptions.Delegate.CPU
                ),
            )
            if self.running_mode_name == "LIVE_STREAM":
                log.warning("LIVE_STREAM running_mode is not implemented; falling back to VIDEO mode.")
                self.running_mode_name = "VIDEO"
            running_mode = (
                vision.RunningMode.IMAGE
                if self.running_mode_name == "IMAGE"
                else vision.RunningMode.VIDEO
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_hands=self.num_hands,
                min_hand_detection_confidence=self.min_hand_detection_confidence,
                min_hand_presence_confidence=self.min_hand_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            try:
                self._landmarker = vision.HandLandmarker.create_from_options(options)
            except Exception as gpu_exc:
                if self.delegate_name == "GPU":
                    log.warning("GPU delegate failed (%s); falling back to CPU.", gpu_exc)
                    base_options = mp_python.BaseOptions(
                        model_asset_path=str(self.model_path),
                        delegate=mp_python.BaseOptions.Delegate.CPU,
                    )
                    options = vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=running_mode,
                        num_hands=self.num_hands,
                        min_hand_detection_confidence=self.min_hand_detection_confidence,
                        min_hand_presence_confidence=self.min_hand_presence_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._landmarker = vision.HandLandmarker.create_from_options(options)
                    self.delegate_name = "CPU"
                else:
                    raise

            self._mp = mp
            self._last_timestamp_ms = -1
            self._initialized = True
            self._init_error = ""
            log.info(
                "Initialized MediaPipe HandLandmarker (mode=%s, delegate=%s, num_hands=%d)",
                self.running_mode_name,
                self.delegate_name,
                self.num_hands,
            )
            return True
        except Exception as exc:
            self._init_error = f"Failed to initialize HandLandmarker: {exc}"
            log.exception(self._init_error)
            return False

    def reset_state(self) -> None:
        self._identity.reset()
        self._confidence.reset()
        self._last_timestamp_ms = -1

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        frame_id: int = 0,
        mirrored: bool = True,
    ) -> TrackingResult:
        """Run landmark inference on a single BGR frame and normalize detected hands."""
        h, w = frame_bgr.shape[:2]
        if not self._initialized or self._landmarker is None or self._mp is None:
            return TrackingResult(
                timestamp=timestamp,
                frame_id=frame_id,
                width=w,
                height=h,
                error=self._init_error or "HandTracker not initialized",
            )

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        try:
            if self.running_mode_name == "IMAGE":
                mp_result = self._landmarker.detect(mp_image)
            else:
                ts_ms = int(timestamp * 1000.0)
                if ts_ms <= self._last_timestamp_ms:
                    ts_ms = self._last_timestamp_ms + 1
                self._last_timestamp_ms = ts_ms
                mp_result = self._landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            inf_ms = (time.perf_counter() - t0) * 1000.0
            log.warning("HandLandmarker inference error: %s", exc)
            return TrackingResult(
                timestamp=timestamp,
                frame_id=frame_id,
                width=w,
                height=h,
                inference_ms=inf_ms,
                error=str(exc),
            )

        inf_ms = (time.perf_counter() - t0) * 1000.0
        detections: list[HandDetection] = []
        aspect_ratio = w / max(1, h)

        if mp_result.hand_landmarks:
            for idx, lm_list in enumerate(mp_result.hand_landmarks):
                lm = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float64)
                wlm = None
                if mp_result.hand_world_landmarks and idx < len(mp_result.hand_world_landmarks):
                    wlm = np.array(
                        [[p.x, p.y, p.z] for p in mp_result.hand_world_landmarks[idx]],
                        dtype=np.float64,
                    )

                raw_label = "Right"
                raw_score = 0.75
                if mp_result.handedness and idx < len(mp_result.handedness) and mp_result.handedness[idx]:
                    cat = mp_result.handedness[idx][0]
                    raw_label = str(cat.category_name or "Right")
                    raw_score = float(cat.score)

                # When the image is already horizontally mirrored (selfie view),
                # MediaPipe reports anatomical handedness inverted relative to the
                # user's real right/left hand. Flip it back so "Right" means user's right hand.
                if mirrored:
                    raw_label = "Left" if raw_label.lower() == "right" else "Right"

                det = HandDetection(
                    track_id=0,
                    handedness=raw_label,
                    handedness_score=raw_score,
                    landmarks=lm,
                    world_landmarks=wlm,
                    timestamp=timestamp,
                )
                detections.append(det)

        detections = self._identity.update(detections, timestamp)
        valid_hands: list[HandDetection] = []
        for det in detections:
            assessment = self._confidence.evaluate(det, timestamp)
            if assessment.is_valid:
                det.normalized = normalize_hand(
                    det.landmarks,
                    handedness=det.handedness,
                    aspect_ratio=aspect_ratio,
                    scale_mode=self.scale_mode,
                    world_landmarks=det.world_landmarks,
                )
                valid_hands.append(det)

        return TrackingResult(
            timestamp=timestamp,
            frame_id=frame_id,
            width=w,
            height=h,
            hands=valid_hands,
            inference_ms=inf_ms,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._initialized = False
        log.info("HandTracker closed.")
