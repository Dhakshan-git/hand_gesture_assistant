"""Composite confidence and temporal consistency scoring for hand landmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmark_model import HandDetection


@dataclass(slots=True)
class ConfidenceAssessment:
    confidence: float
    temporal_consistency: float
    visibility: float
    is_valid: bool
    reason: str = ""


class ConfidenceEvaluator:
    """Scores each detected hand for reliability, frame visibility, and temporal smoothness."""

    def __init__(
        self,
        min_composite_confidence: float = 0.48,
        max_landmark_jump: float = 0.38,
    ) -> None:
        self.min_composite_confidence = float(min_composite_confidence)
        self.max_landmark_jump = float(max_landmark_jump)
        self._prev_landmarks: dict[int, tuple[np.ndarray, float]] = {}

    def reset(self) -> None:
        self._prev_landmarks.clear()

    def evaluate(self, detection: HandDetection, timestamp: float) -> ConfidenceAssessment:
        lm = detection.landmarks
        if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
            return ConfidenceAssessment(0.0, 0.0, 0.0, False, "invalid landmarks")

        # Visibility: penalize landmarks pushed strongly outside the frame borders
        in_x = (lm[:, 0] >= -0.02) & (lm[:, 0] <= 1.02)
        in_y = (lm[:, 1] >= -0.02) & (lm[:, 1] <= 1.02)
        visibility = float(np.mean(in_x & in_y))

        # Anatomical sanity: wrist-to-middle-MCP shouldn't collapse to near zero
        palm_len = float(np.linalg.norm(lm[0, :2] - lm[9, :2]))
        palm_wid = float(np.linalg.norm(lm[5, :2] - lm[17, :2]))
        anatomy_ok = max(palm_len, palm_wid) > 0.025
        anatomy_score = 1.0 if anatomy_ok else max(0.0, max(palm_len, palm_wid) / 0.025)

        # Temporal consistency: reject sudden teleport jumps caused by false detections
        temporal = 1.0
        prev = self._prev_landmarks.get(detection.track_id)
        if prev is not None:
            prev_lm, prev_t = prev
            dt = timestamp - prev_t
            if 0.0 < dt < 0.35:
                mean_disp = float(np.mean(np.linalg.norm(lm[:, :2] - prev_lm[:, :2], axis=1)))
                max_disp = self.max_landmark_jump * max(0.4, min(2.0, dt / 0.033))
                if mean_disp > max_disp:
                    temporal = max(0.0, 1.0 - (mean_disp - max_disp) / max(0.1, max_disp))
                else:
                    # Smooth decay only for very large legitimate swings
                    temporal = max(0.55, 1.0 - mean_disp / max(0.2, max_disp * 2.5))

        # Only refresh the reference baseline with anatomically plausible, non-jumping
        # detections (or after a gap > 0.35s) so one false-positive teleport never
        # poisons the baseline and rejects the real hand on the next frame.
        if (anatomy_ok and visibility >= 0.72 and temporal >= 0.25) or prev is None or (timestamp - prev[1]) >= 0.35:
            self._prev_landmarks[detection.track_id] = (lm.copy(), timestamp)

        # Prune old track entries occasionally
        stale = [tid for tid, (_, t) in self._prev_landmarks.items() if (timestamp - t) > 2.0]
        for tid in stale:
            del self._prev_landmarks[tid]

        score = float(np.clip(
            0.35 * detection.handedness_score
            + 0.30 * visibility
            + 0.20 * temporal
            + 0.15 * anatomy_score,
            0.0,
            1.0,
        ))
        is_valid = (
            score >= self.min_composite_confidence
            and visibility >= 0.72
            and anatomy_ok
            and temporal >= 0.25
        )
        reason = ""
        if not is_valid:
            if not anatomy_ok:
                reason = "hand too small or occluded"
            elif visibility < 0.72:
                reason = "hand partially outside frame"
            elif temporal < 0.25:
                reason = "unstable landmark jump"
            else:
                reason = "low detection confidence"

        detection.confidence = score
        detection.temporal_consistency = temporal
        detection.visibility = visibility
        return ConfidenceAssessment(score, temporal, visibility, is_valid, reason)
